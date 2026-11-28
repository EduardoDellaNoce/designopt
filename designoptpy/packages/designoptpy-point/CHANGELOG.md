# Changelog

## Unreleased

First-release summary. No version of `designoptpy-point` has been released yet.
This distribution provides point optimization: the search for one best design. Import it through `designoptpy.point`.

- **Breaking:** the distribution is `designoptpy-point` and the import namespace is `designoptpy.point`. Before, they were
  `designopt-point` and `designopt.point`. No alias keeps the old names.
- Point choice names follow the choice-name rule of `designoptpy.core.choices` (ASCII letter case and `_` against `-` do
  not count; nothing else changes): solver names of `solve`, `describe_solver`, and `list_solvers`, derivative stencils,
  inverse-update forms, constraint selection, pivot rules, Bayesian kernel, basis, gradient, and uncertainty names, MMA,
  SQP, Pareto, sampling, linear-program, coefficient-extraction, benchmark-regime, and plot choices
  (`line_type`, `show_grid="minor"`, `stage`, `subplot_structure`, `gradient_policy`, `objective_curve`, `column`).
  `ScipyMinimizeOptions.method` now names one of the `scipy.optimize.minimize` methods and stores its SciPy spelling, so
  `"slsqp"` is stored as `"SLSQP"`; before, any text was stored and SciPy rejected an unknown name at run time. Option records
  and results store the canonical name, also `MappedOptimizationResult.response_retention`. Results do not change for a
  spelling that was accepted before. Error messages for an unknown name list the canonical names, also the
  `describe_solver` error, and a non-string value raises `TypeError`.
- **Breaking:** `FunctionEvaluation` now lives in `designoptpy.core.numdiff`. Before, it was `designoptpy.point.coefficients.FunctionEvaluation`.
  No alias keeps the old location. Import it from the core module; coefficient recovery accepts it unchanged, and the core
  finite-difference functions now accept it too and keep its metadata per call.
- **Breaking:** the `DerivativePolicy` steps are `gradient_step`, `jacobian_step`, and `hessian_step`. Before, they were
  `gradient_relative_step`, `jacobian_relative_step`, and `hessian_relative_step`. No alias keeps the old names; the defaults, the domain
  (positive finite real scalars), and the validation do not change. Reason: with the new `use_relative_step_size=False` these fields hold
  absolute steps, and the new names match `LocalOptions` and `LeastSquaresOptions`. `DerivativePolicy` is now an immutable array record
  with exact value comparison, so a policy with an array `typical_x` compares and copies safely.
- Visible change: `PlotOptions.save_path` and the `save_folder` of `plot_bayesian_progress_1d` save through
  `designoptpy.core.plotting.save_figure`: raster images have 200 dots per inch (before 100) unless `save_options` gives
  `"dpi"`, the saved image stays the whole figure, and each image gets the editable figure file `<name>.pickle.gz`. The
  `save_options` entry `"pickle_file": False` leaves the file out and is not passed to `Figure.savefig`.
- Plots: the Bayesian frames and history and the one-pair population view are golden landscapes, 6.4 by 3.955 inches (before
  6.4 by 6.0, 6.4 by 5.2, and 5.6 by 5.0). The three stacked panels of `plot_point_design_variable_summaries` are a golden
  portrait, 5.253 by 8.5 inches (before 4.8 by 8.4). Figures with side-by-side panels keep their sizes.
- The colorbar, line-search, iteration, and coordinate tick labels use module-level formatters instead of local functions,
  so their figures can be pickled. The labels do not change.
- Plots: every point plot that creates its own figure uses the shared DesignOptPy figure style (Computer Modern, Paul Tol colors, constrained layout).
  Caller axes keep the caller's style. Green marks only feasible, accepted, or kept designs, and red only infeasible, rejected, or discarded ones, each with a second cue.
  Legends sit above the panels. Default variable names are math text (`$x_{1}$`).
- Plots: an integer `contour_levels` places the levels at value quantiles of the sampled field, and backgrounds are a light filled field with thin contour lines.
  Before, Matplotlib chose evenly spaced levels, and steep fields showed few levels in their valleys. Colorbars state "levels at quantiles".
- Plots: the objective colorbars of `plot_point_optimization_results` and `plot_point_optimization_contour_2d` say "levels at quantiles"
  only when the quantile rule set the levels. Before, they said so also for a constant field or when fewer than two rounded levels
  remained, where Matplotlib chose the levels.
- Plots: `plot_constraint_boundaries_2d` draws inequality boundaries dark grey and equality boundaries dashed purple (were red and blue), width 1.6 (was 2), with labels `inequality boundary <k>` and `equality boundary <k>` (were `Inequality Constraint <k>` and `Equality Constraint <k>`).
  The dashboard and the constraint-progress plot shade the inequality-infeasible region with red hatching.
- Plots: `plot_constraint_optimization_progress` shows three panels for two variables (design space, objective, largest violation) instead of two, and marks feasible designs with green circles and infeasible designs with red crosses (`ConstraintValues.feasible`).
  The `initial_point` and `final_point` style options take line-marker properties, as in `plot_point_gradient_progress`.
- Plots: the dashboard objective panel shows the objective with a dotted final-value line; the separate "Final-value error" line is removed. Peer "final minus current" panels share one y scale, and per-variable panels keep the variable's marker.
- Plots: `plot_objective_value_progress_nd` arranges its panels in a grid of up to three columns and colors recorded designs by iteration (light is early), also in the objective history. Before, the colors showed the objective value without a key.
- Plots: `plot_point_gradient_progress` zooms its left panel to the current step and names the gradient norm, step length, and arrow scale.
- Plots: the dashboard's schematic gradient arrow starts at the start design and is shortened to stay inside the plotted slice (it started at the lower grid corner). The constraint-progress reference arrow is drawn only when `arrow_scale` is at least 0.03.
- Plots: `plot_point_optimization_results` takes `gradient_policy` and `gradient_options`. `"reference"` (default) keeps the
  finite-difference arrow at the start design; the new `ReferenceGradientOptions` sets its relative step, typical magnitudes, stencil, and
  batch switch. `"retained"` draws the first saved `GradientIteration` gradient whose origin lies inside the plotted slice, with the legend
  "retained gradient, iteration <k> (ascent, schematic)", and makes no callback. `"none"` draws no arrow and makes no derivative call.
  The arrow has the artist identifier `"summary-gradient-arrow"`. Before, the dashboard drew only the reference arrow with the default
  derivative settings. The default dashboard draws the same arrow and makes the same calls.
- Plots: `plot_point_optimization_results` takes `pairwise_projections`, `selected_pairs`, and `maximum_history_ticks`.
  `pairwise_projections=True` adds one panel per coordinate pair (every pair `i < j`, or the zero-based `selected_pairs` in their order)
  with the recorded path and the recorded designs colored by their recorded objective value. `maximum_history_ticks=m` places the ticks
  of every iteration axis at no more than `m` retained iteration coordinates, always with the first and the last. Before, the dashboard
  drew no pairwise panels and only automatic ticks. The defaults draw the same dashboard as before.
- Plots: new `plot_point_design_variable_summaries` draws one figure per design variable with three panels on one iteration axis:
  the value history, the final minus current values (one y range with the values), and the normalized history. It returns one
  `PlotResult` per variable. Before, only the single dashboard showed per-variable panels.
- Plots: the Pareto view rings only final population members that are not Pareto designs, so the front keeps its colors.
- Plots: `plot_point_multiobjective_optimization_results` with `use_design_space_as_axis_limits=True` raises `ValueError` before drawing
  when a displayed design coordinate has an infinite bound. Before, Matplotlib raised "Axis limits cannot be NaN or Inf" after the
  figure was created. Valid calls draw the same figure.
- Plots: new `plot_point_scalarized_objective_results` draws the raw objective columns of a scalarized run (one scalar built from
  several objectives): a matrix with each column's history on the diagonal and pairwise objective projections colored by the recorded
  scalar, the final-minus-current difference of each column, and the normalized columns and their differences. It evaluates the
  problem objective once on the recorded designs, outside the solver counts, or draws caller rows (`base_objectives`) without a
  callback. A `+inf` value is unavailable and shows as a gap. A finite value above `1e307` in magnitude is an input error,
  because Matplotlib cannot place axes near the float64 limit. Before, no view showed the raw columns of a scalarized run.
- Plots: `plot_population_progress` shows one panel for two variables (it showed both axis orders) and a scatterplot matrix of at most five variables otherwise. Stage figures show at most three coordinate pairs (particle swarm: nine), and the title names the cap.
  Static population figures zoom each variable whose central designs (1 to 99 percent quantiles) span at most 15 percent of its axis, keep the bounds for a population collapsed to a point, and state the zoom and the markers outside the views in the title.
- Plots: the constraint-progress plot draws the feasibility of the latest shown design on top, names the shared feasibility tolerance, and draws it as a dotted line when it is visible on the violation axis.
  The violation axis is symmetric logarithmic (linear up to the tolerance) when the violations span more than two decades, so small violations of infeasible designs stay apart from zero. The history-only view (other than two variables) also draws the start objective at iteration 0.
- Plots: `plot_point_optimization_contour_2d` samples the objective twice as densely by default (`grid_relative_step_size=0.005`, was 0.01), so narrow curved valleys get smooth contour tips. Tradeoff: four times the objective evaluations of the default grid.
- Plots: in animations, legend entries that describe the end of the run carry a mark: "(end result)" for the final value and the accepted step, whose reference lines are drawn from the first frame, and "(at end)" for the final design, which appears only at the end.
- Plots: `plot_bayesian_progress_1d` draws expected improvement in a lower panel on the same design axis (was a twin y-axis), also as an empty panel with a note in the initial frame, and draws the uncertainty as a band.
  A band edge `mean +/- 1.96 * standard_deviation` that overflows to an infinity (`|mean| + 1.96 * standard_deviation` above about 1.8e308) raises `ValueError`. Before, the frame silently drew no band.
- Plots: the animation slider label defaults to `"frame"` (line search: `"trial"`), and the slider hides its zero-based number; the figure title names the iteration or trial.
  The slider keeps a caller's constrained-layout rectangle and only raises its bottom; a rectangle without panel space above the slider raises `ValueError`.
- Plots: positive histories (objective values, gradient norms, step lengths) whose values span more than two decades use a logarithmic axis. Histories of more than 40 points drop their markers; in variable histories, neighboring variables then take different line styles.
- Plots: objective panels of the constraint-progress plot mark infeasible designs with red crosses. In the history-only view, a start objective far outside the recorded range sits on the axis edge as a triangle with its value, so the history keeps its detail.
- Plots: the differential-evolution and genetic-algorithm stage figures write the number of designs of each survivor decision into the survivor legend.
- Plots: `plot_point_gradient_progress` takes `arrow_scale=None` by default: each arrow of the local view is drawn as long as the step, and the legend states the gradient and search-direction norms.
  Before, a fixed multiple (0.01) made the local view huge for long search directions and hid the gradient. A number keeps one shared multiple for both arrows. The 3-D local view uses equal spans in a cubic box.
- Plots: `plot_constraint_optimization_progress` has the option `evaluate_start_constraints` (default True). It evaluates the constraints once at the start design, so the violation history starts at iteration 0 and the start shows its feasibility.
  The extra evaluation can run constraint callbacks once more; it does not change the solver counts. The tolerance value is written once per figure.
- Plots: the particle-swarm stage figure has one legend for all panels between the title and the panels. Differential-evolution and genetic-algorithm stage figures draw the connector lines of at most 12 evenly spaced targets or couples (the title states the count) and name each connector kind in the legend.
- Plots: the generic `plot_population_progress` view shows each coordinate pair once, in the lower triangle of a scatterplot matrix of up to six variables (was every ordered pair of up to five). `plot_population` names the two shown variables of a larger problem.
- Plots: `plot_bayesian_progress_1d` shades the 95 % interval (mean plus or minus 1.96 standard deviations), as `plot_bayesian` does (was one standard deviation).
- Plots: numbers below 0.001 or from 100000 on use a power of ten, and NaN reads "unavailable".
- Plots: design-space panels of two coordinates whose bound spans differ by at most a factor of four use equal scaling (one unit has the same length on both axes), in static and animated views.
  The differential-evolution and genetic-algorithm stage figures of two variables use one row of four square panels (was a two-by-two grid), and their first-row legends have equal heights, so the stage names line up.
- Plots: dense paths (more than 40 designs) in `plot_objective_value_progress_nd` and `plot_point_gradient_progress` mark about ten landmark designs ("recorded design, 1 of every 30") instead of every design.
  `plot_gradients` draws even and odd iterations of a dense history as two lines, so an alternation does not fill a band; the panel titles name the quantities.
- Plots: `plot_objective_value_progress_nd` of three to six variables places all coordinate pairs in the lower triangle of a scatterplot matrix with the objective history in the upper-right corner and one legend for both (was a grid of up to three columns).
- Plots: animations freeze the constrained layout of the initial frame, so the panels keep one rectangle in every frame. A later window resize does not lay the panels out again.
- Plots: constraint boundaries of one kind take different line styles (inequalities: solid, dash-dot, dotted, dash-dot-dot; equalities: dashed, long dashes, dash pairs) and get one legend entry each, up to four per kind. A caller `linestyles` applies to all of them.
- Plots: constraint-progress views mark feasible designs green also in the objective panel; the results summary and dashboard objective panels mark infeasible recorded designs with red crosses.
- Plots: `plot_point_gradient_progress` uses arrow-shaped legend keys, draws the step line below the arrows, and outlines the local-view window in the whole-space panel.
- Plots: the particle-swarm stage figure draws the velocity arrows of at most 12 evenly spaced particles (the title states the count), with an arrow-shaped legend key.
- Plots: `plot_bayesian_progress_1d` writes "expected improvement numerically zero on the whole grid" with the largest value when it is at most 10^-12 of the objective range, instead of drawing rounding noise as a curve; the acquisition title names the dotted selected-design line.
  `plot_bayesian` marks the best evaluated design and draws a rug of the evaluated positions.
- Plots: `plot_bayesian_progress_1d` has four new keywords. `max_evaluation_points` (default 1000000) caps `number_evaluation_points`; a larger grid raises `ValueError` before the grid exists and before any objective call.
  `objective_curve` (default `"evaluate"`, the old behavior) chooses the objective curve: `"omit"` draws none and calls nothing, and a finite `(n, 2)` array is drawn as `objective (supplied)` without calls. Before, the frames always evaluated the objective on the grid.
  `acquisition_function` (default None, expected improvement) draws the acquisition of the run: `probability_of_improvement` gives "probability of improvement (PI)" texts and a zero test against 1, and another callable gives "acquisition" texts without a zero test. Before, the frames always drew expected improvement, also for a run that used another acquisition.
  `figure_options` applies Matplotlib figure properties to every frame. The default values keep every frame unchanged.
- Plots: `plot_bayesian_progress_1d` pads the iteration number of `Iteration-<n>.png` to the digits of the largest retained iteration number. Before, it padded to the digits of the record count, so a sparse history wrote `Iteration-5.png` after `Iteration-100.png`; the new names sort in iteration order.
- Plots: new `plot_bayesian_history` draws the best objective and the largest acquisition value of each retained Bayesian iteration against the iteration number, in two panels.
  It reads only the scalar records, so it works for any number of design variables, needs no retained model, and calls no objective. A gap in the retained iteration numbers or an unavailable value breaks the lines, so the plot claims no values between retained records.
- Plots: the multiobjective view of one variable plots every objective of the Pareto designs over that variable; with more variables, the panel title names the projection and fitted axis ranges. The ring label is "final member not in the archive".
- Plots: the generic population view names the method of the record type in its title. Zoomed static population figures mark designs outside a zoomed window with grey triangles on the nearest edge.
- Plots: numbers from 1000 to 100000 are rounded integers (2510, not 2.51 x 10^3).
- Plots: `plot_point_optimization_results` defaults to `subplot_structure="grid"` (two columns; was `"horizontal"`), so the equal-scale design slice stays readable; objective colorbars are insets next to their panel, so an equal-aspect slice has no gap before its colorbar.
- Plots: the differential-evolution, genetic-algorithm, and particle-swarm stage figures trace one decision through all stages with dark rings and lines (the first target whose trial was accepted, the first couple that crossed over, the particle with the largest velocity); the title states it.
  A note counts the designs that stack on one point ("100 members here", "74 kept, 26 discarded here"). Survivor counts read "target kept: 12".
- Plots: legend entries of features that a frame does not show (an empty marker set, a final design not reached yet, a survivor decision with no design) stay in place in animations and are faded, with a note above the slider, so legends and panels do not move between frames and no row is blank. Survivor entries state their count and stay readable also for a count of zero.
- Plots: the results summary and dashboard mark an infeasible start design with a red cross (one evaluation of the constraint sources at the start; it does not change solver counts). Their path panels and the gradient whole-space panel use equal scaling.
- Plots: `plot_point_line_search_progress` animations ring the current trial; trial guides have a legend entry; step-size ticks use powers of ten below 0.001. Bayesian progress frames share one left panel edge, and the numerically-zero note states that the search still returns its largest candidate.
- Plots: population and stage panels draw the objective field lighter, so markers stand out; thinned dense paths are more opaque. Population objective progress names its path "best-so-far design sequence". The constraint history view writes an off-scale start value in its legend.
- Plots: legends of static population figures list shown entries first and keep absent entries as transparent trailing rows, so no gap opens inside a legend. Highlighted rings in stage figures carry names (target, donor members, child, candidate, now, next), and stack counts sit in a panel corner with a leader line.
  Animated objective and constraint views ring the current design. Light item colors are drawn darker as history lines. The constraint history view joins an off-scale start to the first record with a dashed link, and the multiobjective view states the magnification of a narrow fitted axis.
- Plots: highlighted rings in stage figures carry their role by shape and edge line style (for example a solid circle for the differential-evolution target, dashed circles for its donor members, a dotted circle for the donor, a solid square for the trial), with one legend key per role in each panel. Ring names are placed collision-aware with leaders on white boxes.
- Plots: `plot_population_progress` has the option `selected_pairs`: the coordinate pairs that an algorithm-stage figure shows, instead of the first pairs. One selected pair gives the differential-evolution and genetic-algorithm stages a two-by-two grid of large panels, for reports and teaching. The generic view rejects the option.
- Plots: `plot_population_progress` rejects a `selected_pairs` coordinate that is not an integer (for example `0.7` or `True`) and a pair that does not hold two coordinates with `ValueError`. Before, it truncated such a coordinate silently, so another pair was drawn.
  The message is now "selected_pairs must contain distinct valid zero-based coordinate pairs.", the message of `plot_objective_value_progress_nd`, so both selectors read the same.
- Plots: `plot_population_progress` has the option `column`: `"full"` (the default, unchanged output) or `"single"`, a stage figure 3.4 inches wide with 9-point text for one column of a two-column paper.
  At one column, each pair takes a two-by-two grid of its four stages (particle swarm: two columns of panels), lines are 0.85 and markers 0.7 of their full-width size, and the title, footnote, and long legend entries break into lines.
  Without `selected_pairs`, the figure shows four panels: the first pair of a staged figure, or the first four particle-swarm pairs; the title names the cap.
  The generic view (`stage="none"`) and the fallback without generation records reject `"single"` with `ValueError`; an unknown column raises `ValueError`, and so does a one-column particle-swarm grid of more than two columns.
  A one-column animation grows by its slider band, so the panels keep the room of the static figure; with the default slider rectangle, the slider starts at 0.16 of the width, so its label stays inside the figure.
- Plots: stage figures reserve a band for their legends, so the panels keep their size; highlighted rings have a white halo and a links key, names use a text halo, and stack counts avoid highlighted marks.
- Plots: stack counts in stage figures count the designs within 0.5 % of the bound range of both plotted coordinates of the most crowded design (was a grid of 0.5 % cells of the axis span, which split a stack on a cell edge); a footnote states this once, a static figure without a count omits it, and the note names the counted set ("64 next particles here").
  Ring names and counts are placed at the nearest position that stays in the panel and covers the fewest markers, highlight links, and other names; a list of names can break into lines. Trial and candidate squares sit inside their rings, so a trial on its target leaves both visible.
  Survivor legends pair the outcomes (kept and rejected, then replaced and accepted). The particle-swarm step is a thick arrow with its own legend key, and the pulls to the bests are thin dashed lines.
  The gradient whole-space panel draws the local-view box above the final-design marker. The Bayesian acquisition axis reads "expected improvement", and the progress frames start their panels at 18 % of the figure width.
- Plots: animated reference lines of the final value and the accepted step say "(end result)"; "(at end)" is kept for marks that appear only at the end. An infeasible start in the constraint objective panel has a red edge. A highlighted ring on its trial or candidate square is drawn larger, so both marks show. Arrow names in the gradient local view sit past the arrow head; 3-D axis labels have more padding; the local view has a 20 % margin.
  Ring names and stack counts also avoid the grey connector lines (at a lower weight), the highlighted step arrow, and the leaders of names placed before them; a long count note may break into two lines.
- Plots: caller `legend_options` keep faded and padding legend rows transparent; the bounds outline uses the declared bounds (a fixed coordinate is a line); caller Pareto styles apply to every objective series of the one-variable view (except label, identifier, and color mapping); a zoomed static population figure keeps every highlighted design inside the window; a legend entry whose data has no finite position counts as absent; stack counting uses bounded memory.
- Plots: design-space panels show the bounds with a 3 % display margin and a thin grey outline at the bounds, so designs on a bound stay clear of the spines (`DESIGN_MARGIN`).
- Plots: the Pareto colorbar follows a caller colormap, a fixed caller color gets no colorbar, and an empty Pareto archive draws empty panels (it raised an error).
- Plots: a `levels` entry in the contour options replaces the level count, and more than 256 contour bands no longer exceed the colormap. A caller `label` in the constraint-boundary options names the boundaries in the legend. `legend_options` keep the legend entries, title, and fonts, and their `fontsize` and `title_fontsize` resize them.
- Plots: caller style options replace the plot defaults instead of raising a duplicate-keyword error. This covers `cmap`, `norm`, `vmin`, and `vmax` of colored points, a `label` of the violation history, and the arrow geometry of gradient arrows.
  A gradient arrow without a visible color gets no legend key, and the Pareto view rings every final member that is not exactly an archive row.
- Plots: `plot_population_progress(selected_variables=...)` shows any chosen variables, in the given order, in the generic current/next matrix, with no upper limit.
  Before, only the first `MAX_MATRIX_VARIABLES` variables could be shown. The default is unchanged. A selection of `k` of `n` variables gives `k(k - 1)/2` panels and the title note `", k of n variables"`.
  An algorithm stage and the fallback without generation records reject a selection with `ValueError`, so a selection is never ignored. A two-variable selection `(1, 0)` draws the contour of its own orientation; before, the contour of a swapped panel was dropped.
- Plots: new `objective_landscape(result, first=0, second=1, *, resolution=100, use_design_space_limits=True, max_evaluations=1_000_000, batch_size=None)` evaluates the plotted scalar once on a grid of two coordinates and returns a `LandscapeGrid` (`first`, `second`, nodes `x` and `y`, `values[row, column]`).
  `plot_point_optimization_results`, `plot_point_optimization_contour_2d`, `plot_point_gradient_progress`, `plot_constraint_optimization_progress`, and `plot_population_progress` take it as `landscape_grid=` and draw it without objective calls, so several views share one evaluation.
  The standalone contour then takes `objective=None`.
- Plots: landscape views take `max_landscape_evaluations` (default 1,000,000 grid points, summed over the evaluated grids of the view, checked before any callback; `None` removes the cap) and `landscape_batch_size` (rows per callback call; default `None`, one call per grid).
  Before, any grid size was evaluated in one call. Behavior change: the default cap rejects grids that were accepted before, for example `contour_resolution` above 1000, or more than 100 pairs at resolution 100 in `plot_objective_value_progress_nd`.
  Reason: it rejects runaway callback work before the first call, and it equals the default node limit of the DesignOptRs fields. `None` restores the unlimited behavior. The values do not depend on the batch size.
- Plots: positive infinity in an objective landscape is shown as a grey hatched "objective unavailable" area instead of raising: levels, field, and colorbar use the finite values, the hatch covers the grid cells that the field leaves out (each cell with an unavailable corner), and the dashboard surface has holes there.
  The contour lines leave out the same cells, and a contour line option `corner_mask` other than `False` raises `ValueError`, because it would draw lines inside the hatch.
  NaN and negative infinity still raise, and a landscape without a finite value raises. The message `"objective must return one finite scalar per contour point."` (and `"... per grid point."` of the standalone contour) becomes `"objective must return one scalar per landscape point."`, because finiteness is no longer required.
- `simplex` reports `INFEASIBLE` only with a separating certificate that holds on the supplied rows. Compensated sums evaluate the certificate, and each sum has a cancellation error bound.
  A positive Phase I objective without this proof gives `NUMERICAL_ERROR`, because it can be cancellation noise on a feasible problem. `solve_quadratic_program` start repair reports the same status.
- `simplex` forms the lower-bound shift with one compensated sum, so a small product survives when large products cancel. Fixed coordinates `[1, 1e16, -1e16]` on `x1 + x2 + x3 = 1` no longer report a false `INFEASIBLE`.
  Tradeoff: the shift can change a right-hand side in its last digits, and that can move a pivot path that rounding decides.
- `simplex` proves `INFEASIBLE` only with an exact coefficient sign on each coordinate without a bound in the descending direction, so a small remainder cannot hide a distant feasible point. An unsafe product rejects the proof.
  The proof has one multiplier per supplied row and none per bound, because it already minimizes the combined row over the box.
  Tradeoff: a truly infeasible problem with general real rows and a free coordinate in the Phase I basis can report `NUMERICAL_ERROR`.
- `simplex` reports `UNBOUNDED` only after a check on the supplied model: an origin feasible within rounding and an improving recession direction. A failed check or a Phase I ray gives `NUMERICAL_ERROR`.
  The row slopes of the direction use exact signs, because a rounding-level slope grows without limit along a ray. A sum beyond the float64 range also fails the check.
  Tradeoff: a truly unbounded problem with a binding row of general real coefficients can report `NUMERICAL_ERROR`. On two random problem sets of 2700 problems each, 41% to 44% of true `UNBOUNDED` results became refusals, including every result of the family with general real equality rows.
  Limit: the origin check stays relative, so rows that are inconsistent only at a rounding level, such as `3*x1=1`, `3*x1=1+2^-51`, can still report `UNBOUNDED`.
- `simplex` keeps the sum correction of a shift product when splitting overflows, so fixed coordinates `[1, 1e308, -1e308]` on `x1 + x2 + x3 = 1` no longer fail.
- Differential evolution, particle swarm, the genetic algorithm, and CMA-ES select feasible first by default, through `constraint_selection`.
  A feasible design beats an infeasible one, feasible pairs compare the objective, and infeasible pairs compare the largest tolerance-adjusted excess, then the objective.
  Objective agreement cannot stop a population with an infeasible member.
  `constraint_selection="scalar-merit"` keeps the scalar comparison. A merit term in `EvaluationOptions` has an effect only there, and setting one with `"feasible-first"` raises `ValueError`.
  Tradeoff: directly constrained population results move, and a run can use more evaluations. Problems without constraints do not change.
- Population iteration records keep `population_constraint_excess`, the excess that selection used.
- **Breaking:** `objective_base_terms` returns an `ObjectiveBaseTerms` record instead of a tuple of four matrices.
  The record keeps `raw`, `nominal`, `lower`, and `upper` and adds the term-definition masks `has_nominal`, `has_lower`, and `has_upper`: True per objective column where the target is defined (not NaN).
  Scalarization selects the term of each column with these masks. A defined term of a zero-weight column is the exact `0.0`.
  Before, an overflowing deviation of a zero-weight column gave NaN and two NumPy warnings; every result that was finite before is unchanged.
  Limit: a mask marks a declared target; it does not certify a finite term.
- `SamplingOptions.lazy_sampling` (default False) generates the rows of each batch of `sampling_optimization` just before the batch is evaluated.
  Each batch takes the remaining initial designs first and asks the sampler only for its missing rows. Explicit `points` with `lazy_sampling=True` raise `ValueError`.
  The default uniform sampler gives exactly the eager rows. Tradeoff: a threshold or callback stop leaves the later rows ungenerated (less memory and no sampler work), but a custom or stratified sampler called once per batch can return another row set.
- `SamplingOptions.max_evaluations` accepts zero. Before, zero raised `ValueError`.
  A zero budget calls no model and no sampler and reports `MAX_EVALUATIONS` with `n_iterations=0`, a NaN objective, `selected_observation_index=None`, and `feasible=None`.
  The design is a placeholder: the first supplied point, or the projected bound midpoint for generated rows. Initial designs with a zero budget still raise `ValueError`.
- **Breaking:** `SamplingOptions.retain_populations` (default True) keeps or drops the evaluated arrays of `sampling_optimization`.
  `SamplingResult.evaluated_points`, `evaluated_objectives`, and `evaluated_constraints` are now `| None`: None when `retain_populations=False`, zero rows when nothing was evaluated.
  `SamplingResult.selected_constraints` is a stored field instead of a property (attribute access is unchanged), so final qualification works without the arrays.
  Counts, decisions, and status do not depend on the switch.
- `ParetoIteration` has four new required fields: `offspring` and `offspring_objectives` (the children evaluated in the generation and their raw objective rows),
  `front_change` (the Hausdorff archive change that the stall test reads; `inf` after a size change or an empty previous archive), and `stall_iterations`.
  Before, these values existed only inside `pareto_search`. Search results do not change. Memory: each retained record also holds its offspring arrays.
  Code that builds a `ParetoIteration` directly must pass the four fields.
- `DifferentialEvolutionIteration` has the new required field `recombination_factors`, the uniform draws that binomial crossover compared with `CR`,
  and the properties `base_vectors` (`x_r1`) and `difference_vectors` (`x_r2 - x_r3`, unscaled and unclipped).
  Before, the record kept only the mask, so the draw behind a decision was lost. The random stream and seeded results do not change.
  Code that builds a `DifferentialEvolutionIteration` directly must pass `recombination_factors`.
- `PopulationOptions.retain_evaluations` and `CovarianceMatrixAdaptationOptions.retain_evaluations` (default False) keep the objective decomposition (`ObjectiveEvaluation`) of every evaluated row.
  The records fill `PopulationIteration.population_evaluations` and `evaluation` (the incumbent; it was always None before), `DifferentialEvolutionIteration.trial_evaluations`,
  and `PopulationOptimizationResult.initial_population_evaluations` and `final_evaluation`. Each entry explains the value at the same index; `None` marks a skipped objective.
  `ObjectiveEvaluator.values_constraints_and_records` and `constraints_then_feasible_records` are the record paths of `values_and_constraints` and `constraints_then_feasible_values`; they make the same callback calls.
  Tradeoff: the penalty and barrier policies run for every evaluated row, also with `penalty_constant=0`, and memory grows with one record per row. Counts, draws, designs, and statuses do not change.
- `NelderMeadOptions.retain_evaluations` (default False) keeps `NelderMeadIteration.trial_evaluations` (one record per trial) and fills `evaluation` with the record of the best vertex.
  `nelder_mead` returns the new `NelderMeadResult`, a subclass of `ConstrainedOptimizationResult`, so existing readers keep working.
  With the option, the result also keeps `initial_simplex` (the evaluated initial vertices in construction order, before the first update sorts them), `initial_simplex_objectives`, and `initial_simplex_evaluations`.
  Zero rows mean that no vertex was evaluated; None means not retained. Under `defer_constraint_witness=True` the records hold `constraints=None` and zero penalty sums. Counts, designs, and statuses do not change.
- Result-signal change, superseding the earlier `STALLED` entry of this release: the archive-stall stop of `pareto_search` is its convergence test again.
  It reports `CONVERGED` with `success` True when rows pass the final archive check, and `INFEASIBLE` when none does. A stall before a hypervolume target also reports `CONVERGED`.
  Rule: each solver reports its own convergence test as `CONVERGED`, also a stall-type test, and its documentation states what the test checks.
  The archive stall checks only that the archive stopped changing; it proves neither a complete front nor Pareto stationarity.
- Result-signal change: a SciPy failure after the population-spread test of `scipy_differential_evolution`, because the exact SciPy check finds a constraint violation above zero, reports `CONVERGED` instead of `STOPPED`.
  The final check then decides feasibility with the problem tolerances, so an infeasible design reports `INFEASIBLE`. A SciPy success keeps `CONVERGED`.
  The spread test checks only that the population objectives agree; it proves neither a global minimum nor stationarity.
- Result-signal change: `scipy_minimize` and `scipy_differential_evolution` return a `MAX_EVALUATIONS` result with `success` False when `problem.evaluation_budget` denies a callback batch.
  Before, the `EvaluationBudgetExceededError` escaped. The result keeps the last iterate or generation best that SciPy reported with its value, or else the start design.
  A denial before SciPy starts gives the start design with a `NaN` objective and `feasible=None`.
  A feasible-start recovery that exhausts its budget therefore reports `MAX_EVALUATIONS` in `feasibility_result`, and `solve` continues from the kept design instead of raising.
- Result-signal change: under `constraint_selection="feasible-first"`, a supplied `convergence_function` of differential evolution, the genetic algorithm, or particle swarm counts only when every member is feasible, as the default test already did.
  Before, a supplied criterion could stop a population with an infeasible member, and the run then reported `INFEASIBLE`. Such a run now continues, and it can end with `MAX_ITERATIONS` and `feasible` False.
  `"scalar-merit"` and problems without constraints do not change.
- `pareto_hypervolume` computes the exact hypervolume of objective rows up to a reference point:
  a rectangle sweep for two objectives and hypervolume by slicing objectives (HSO) for more.
  Exact power-of-two scaling prevents intermediate underflow and overflow. A measure beyond the float64 range is unavailable (`None`),
  and so is a measure whose scaled distances or slice products fall below the normal float64 range, where measure can be lost.
- `ParetoSearchOptions.hypervolume_reference_point` and `hypervolume_target` (default `None`) give Pareto search a checkable success criterion.
  A reached target stops the run with `OBJECTIVE_THRESHOLD`. The final archive check recomputes the hypervolume and reports
  `FINAL_OBJECTIVE_THRESHOLD_FAILED` when removed rows lower it below the target.
  Noisy `optimize_quantities_of_interest_pareto` rechecks the target with the fresh objective rows.
  Results add `final_hypervolume`, `hypervolume_reference_point`, and `objective_threshold`; `ParetoIteration` adds `hypervolume`.
- A population method on a fixed box stops at initialization with `CONVERGED` and zero generations.
- Differential evolution takes a donor coordinate when its draw is below `CR`, so `CR=0` takes only the forced coordinate.
- `PenaltyOptions.rng` (default seed `0`) makes the default inner differential evolution of `penalty_barrier` repeatable: one generator per outer invocation advances across the inner solves.
- New option `PenaltyOptions.equality_penalty_function` (default `squared_equality_penalty`).
  Before, `penalty_barrier` always added the squared equality penalty `sum(h**2) / factor` in both modes.
  The supplied function `P_e` now gives `sum(P_e(h)) / factor` in penalty and barrier mode; it receives the equality residuals and returns nonnegative values or positive infinity with their shape.
  The default reproduces the earlier subproblems bit for bit. `penalty_barrier` still adds no Lagrange multiplier terms and no merit weights; this omission is deliberate, because `augmented_lagrangian` updates its multipliers.
- Pattern search reports `NO_REPRESENTABLE_PROGRESS` without a poll direction unless every coordinate is fixed. Mesh convergence needs an unsuccessful complete poll at the mesh tolerance.
- SQP passes the design bounds and the known merit to its default line search. Each search spends one row fewer per callback, and rounding cannot leave the box.
- MMA reports `NO_REPRESENTABLE_PROGRESS` for a rounded pole or move-bound collision, checked before the reciprocal divisions.
- Active-set stationarity allows a rounding floor of `8*n*eps` of the largest scale for the residual and the Newton correction.
- The score names of `score_good` and `score_bad` are `geometric-mean`, `euclidean-norm`, and `worst-case`, compared exactly. `max` is removed.
- The dashboard's constraint callback is named `constraint_function` instead of `constraints`.
  `EvaluationBudgetExceededError.callback_kind` names the denied callback, replacing `channel`.
  Point-optimization help defines feasible as satisfying the configured optimization constraints.
  Physical feasibility requires the corresponding requirements to be included in those constraints.
- Benchmark definitions hold their classification `regime`, `output_names`, and `output_units`.
  Levy-2 states its all-good regime beside its finite limit; micro-actuator entries state their physical output units.
- Benchmark `MicroActuator3D-Log10Voltage` and its model `electrostatic_parallel_plate_micro_actuator_log10_voltage_model`:
  the three-variable micro-actuator with the pull-in voltage on a base-10 log scale and the upper limit 2.
  The domain, the compensation mask, and the good designs are those of `MicroActuator3D`.
  The log scale gives a regression surrogate a target that spans a few units instead of several decades.
- `plot_constraint_boundaries_2d` draws sampled zero-level inequality and equality boundaries in given axes.
  It returns separate contour-handle tuples and labels each constraint by kind and number.
  Result dashboards and constraint-progress plots share this public helper and retain their style controls.
- Add `CoefficientProbeOptions.max_evaluations` (default `None`, no change). A recovery whose probe rows, or a program validation whose
  four rows, exceed the cap raises `ValueError` before any callback runs. Rows count once per operation; batching, output columns, and fixed coordinates do not add rows.
  Add `ProbeGeometry` and the field `geometry` of `AffineCoefficients` and `QuadraticCoefficients`: the resolved center, steps, free coordinates,
  and declared bounds of the probes (infinite for absent bounds). Before, the geometry stayed private and no cap existed.
- `BayesianOptions.modeled_feasibility` (default `False`): expected feasible improvement. Each iteration fits one model per
  inequality column and searches without constraints and constraint queries. The score is `acquisition * PF` with a feasible
  observation and `PF` alone without one; `PF` is the product of `Phi((t_j - mu_j) / sigma_j)` over the columns, computed by the new
  exported record `FeasibilityModel(inequality_models, tolerances)` and its method `probability(points)`. `BayesianIteration` gains
  `acquisition_kind` (new exported alias `BayesianAcquisitionKind`: `"acquisition"`, `"feasibility_weighted"`, `"feasibility"`),
  `predicted_feasibility`, and `previous_feasibility_model`. The option needs inequality constraints only and excludes
  `use_surrogate_constraints` and `acquisition_gradient="analytic"`; conflicts raise `ValueError` before any callback. Before,
  constraints could only restrict the search (direct queries or predicted means). Limit: the product assumes independent columns.
- `BayesianOptions.max_model_fits` and `max_acquisition_rows` (default `None`): work budgets of the surrogate, independent of the
  evaluation budget. New statuses `OptimizationStatus.MAX_MODEL_FITS` (`"max_model_fits"`) and `MAX_ACQUISITION_ROWS`
  (`"max_acquisition_rows"`) report a denied fit or row request; neither is a success or a useful completion.
  `BayesianOptimizationResult` gains the counters `model_fits` and `acquisition_rows`. A denied refit after a batch keeps the record
  without a model, and the result then returns no surrogate. Tradeoff: SLSQP has no fixed request count, so the row budget stops a
  search instead of shortening it, and the work of that iteration is lost.
- `BayesianOptions.warm_start_hyperparameters` (default `False`): each refit of a response starts at the fitted values of its
  previous fit. It requires `fit_hyperparameters=True`. Tradeoff: fewer likelihood evaluations, but the search can stay near the
  previous optimum, so models, designs, and work counts can change.
- **Breaking:** a Bayesian `model_trainer` takes a fourth argument, the fit context: `model_trainer(points, values, options, context)`.
  Before, a trainer took `(points, values, options)` and could not tell the objective from a constraint column. A three-argument
  trainer now raises `TypeError` at its first fit; no shim accepts the old form. New exported names: `BayesianResponse(kind, column)`
  names the response of a fit (`kind` is `"objective"`, `"inequality"`, or `"equality"`; `column` is the zero-based constraint column,
  `None` for the objective), `BayesianFitContext(response, previous)` is the context, and `fit_bayesian_model(points, values, options,
  *, previous=None)` is the built-in fit that the solver calls. A trainer that returns `fit_bayesian_model(points, values, options,
  previous=context.previous)` reproduces the built-in fit exactly. A `previous` that is not a `GaussianProcess` raises `TypeError`.
  Runs without a trainer, and trainer runs without warm starts, keep their results.
- Result-signal change: `warm_start_hyperparameters=True` with a `model_trainer` is accepted. Before, it raised `ValueError`
  ("warm_start_hyperparameters applies to the built-in model fit; a model_trainer owns its fitting policy.") before any callback.
  Now `context.previous` holds the model that the trainer returned at the previous fit of the same response (`None` at the first fit
  of each response), and the trainer decides how to use it. Reason: a trainer can now warm-start its fits as the built-in fit does.
  The rule that the option requires `fit_hyperparameters=True` stays. Tradeoff: with the option, the solver keeps the last trainer
  model of each response until the next fit of that response.
- Plots: under modeled feasibility, `plot_bayesian_progress_1d` and `plot_bayesian_history` name the plotted score by the record's
  `acquisition_kind`. A frame draws the acquisition times the probability of feasibility (`EI × PF`) or the probability alone, the
  exact score of the search, with the retained feasibility model; the history view draws one series per kind (circles, diamonds,
  squares) and labels the panel `largest search score`. Before, both views would have called such a score expected improvement. Runs
  without modeled feasibility keep every text.
- `BayesianIteration.acquisition_optimizer_outputs` keeps one `AcquisitionOptimizerOutput` per trial start: the optimizer's design,
  negative acquisition, convergence, termination text, iterations, and acquisition evaluations. A custom `acquisition_optimizer` can
  return this record instead of a design vector. Before, only the design was kept. Missing evidence is `None`.
  The tuple is empty when `retain_trial_points` is False. A custom optimizer that returns a value that cannot be converted to a real
  array, for example a `dict` or a nonnumeric string, raises `TypeError` that names both return forms. Before, the conversion error
  passed through (`TypeError` for a `dict`, `ValueError` for a nonnumeric string or a complex value). A numeric string or `None`
  keeps the existing `ValueError` of the shape check. No default, status, count, or seeded result changes.
- Result signal: `expected_improvement` returns `max(I * Phi(z) + s * phi(z), 0)` for a positive deviation `s`, with the improvement `I =
  current_best - mean - exploration` and `z = I / s`. The value of the analytic acquisition gradient (`acquisition_gradient="analytic"`) uses the
  same clamp, so it stays equal to the score, and its gradient is zero where the clamp acts. The exact value is nonnegative, so only a far-tail
  result (`z` below about -37) that is smaller than the rounding error of the two terms changes, and it becomes zero; a NaN score stays NaN. With
  a cumulative probability that keeps subnormal tail values, the two terms can cancel to a tiny negative number (`-1.24e-322` at `z = -38.4`). A
  run whose acquisition search met such a candidate then stopped with `ValueError` ("acquisition_function must return finite nonnegative
  predicted improvement."), and the Bayesian frame views rejected the grid; such a run now continues normally. SciPy `ndtr` returns zero below
  about `z = -37.7`, so with SciPy 1.18 the sum already stayed nonnegative and no current score changes. Seeded runs that never met such a score
  are unchanged. The solver still rejects a negative score of a custom acquisition function.
- `BayesianOptions`, `GaussianProcess`, and `GaussianProcess.fit` accept `kernel`
  (`"squared_exponential"` default, `"exponential"`, `"matern32"`, `"matern52"`, `"rational_quadratic"`), `basis` (`"zero"`, `"constant"`
  default, `"linear"`, `"quadratic"`), and `rational_quadratic_alpha`. The defaults keep every result unchanged. `GaussianProcess.constant_mean`
  is `None` for a basis other than `"constant"`; the new `basis_coefficients` reports the GLS coefficients. The analytic gradient options
  require the default family; `GaussianProcess.fit` checks `likelihood_gradient` also with `optimize_hyperparameters=False`. The `"zero"` basis does not center the responses, so its prior mean is zero in response units.
  For `"rational_quadratic"` the fit also chooses the shape, with the lower bound `1e-6`. The type aliases `GaussianKernelName` and
  `GaussianBasisName` are exported. Before, the point Gaussian process had one squared-exponential kernel with a constant mean, and
  another family needed a custom `model_trainer`. Limit: one shared length scale; no family search.

- Problem records: `OptimizationProblem` holds a scalar or multi-column objective, bounds, `LinearConstraints`,
  `NonlinearConstraints`, integer variables, and an optional `EvaluationBudget`.
  `LeastSquaresProblem` holds a residual problem. Callbacks receive sample-major design matrices.
- One entry point: `solve(problem, solver, options=...)` selects a bundled solver by name.
  `list_solvers` and `describe_solver` describe the solvers without running them. A `SolverSpec` or a custom callable extends the set.
- Bundled solvers: gradient methods (steepest descent, conjugate gradient, quasi-Newton, modified Newton),
  trust region, limited-memory BFGS, Nelder-Mead, CMA-ES, augmented Lagrangian, penalty and barrier methods,
  SLP, SQP, MMA, Gauss-Newton, Levenberg-Marquardt, genetic algorithm, differential evolution, particle swarm,
  pattern search, sampling, Pareto search, and Bayesian optimization.
  Each method has its own options record, iteration records, and explanation.
- SciPy adapters: `scipy-minimize` and `scipy-differential-evolution`.
  Result-signal change: after a SciPy success of SLSQP, L-BFGS-B, TNC, trust-constr, BFGS, CG, Newton-CG, Powell, dogleg, or a trust-region Newton method,
  `scipy_minimize` checks first-order stationarity with `ScipyMinimizeOptions.stationarity` (default on). A failed check reports `STALLED` with `success` False instead of `CONVERGED`.
  SciPy success also covers stops on a small objective or step change, which test no optimality condition.
  The check adds one constraint row, two objective gradients, and one constraint Jacobian, so evaluation counts change.
  Nelder-Mead, COBYLA, COBYQA, and differential evolution keep `CONVERGED` for a SciPy success.
  The check stays: SciPy reports a small-change stop and an optimality stop with the same success flag, so the adapter separates them, as the native gradient methods do.
- Linear and quadratic programs: HiGHS and two-phase simplex LP solvers, an active-set convex QP solver,
  callback LP and QP wrappers, and coefficient recovery from callbacks.
- Workflow options of `solve`: evaluation logging, feasible-start recovery, best-feasible selection, and a refinement phase.
  Result-signal change: a refinement workflow returns the refinement design only when it passes its final check and costs no more
  than a qualified search design. Otherwise the top-level design, objective, status, and `success` come from the search phase.
  A phase whose custom solver leaves `feasible` unset is checked at its design before the selection (one counted row per nonlinear
  constraint callback; linear rows cost none). A custom solver result without a recorded merit policy records the `evaluation`
  policy of its options, so the phases are compared on their configured policies.
  `SequentialOptimizationResult.returned_phase` names the returned phase. Before, the refinement design was always returned.
- Mapped workflows: `optimize_quantities_of_interest`, `optimize_performance_score`, and
  `optimize_quantities_of_interest_pareto` optimize quantities from a bottom-up mapping.
  Result-signal change: with the default gradient solver, `optimize_performance_score` omits the rejection inequality when it is the only
  constraint and constant near the start (no physical feasibility requirement, deterministic mode, accepted start strictly inside the free bounds).
  Finite differences of that constant column cost model rows at every iterate; in a three-variable run the model rows fell from 32 to 15.
  The solver then follows another path, so evaluation counts and returned designs can change. Final qualification still reports `REJECTED_DESIGN`.
- Result signals: `status`, `success`, `converged`, `feasible`, and `budget_exhausted` state why a run stopped.
  Results count the actual callback rows and batches. An evaluation budget is a hard cap on callback rows.
- Retained history: `history_stride` and `history_limit` limit saved records. They do not reduce the model work.
  Plots of histories and populations are in `designoptpy.point.plotting`. Benchmark functions are in `designoptpy.point.benchmarks`.
- Optional extras: `symbolic` (SymPy, for exact symbolic coefficient extraction) and `all`.
- Stability: `extract_program_coefficients_symbolic` is Python only: it wraps SymPy, and DesignOptRs fills its role with
  the numeric `extract_affine_coefficients` and `extract_quadratic_coefficients` (exact symbolic differentiation needs a
  computer-algebra library, which DesignOptRs does not use). Its docstring and its paragraph in the README section
  "Recover coefficients from callbacks" carry the marker, and its contract can change in DesignOptPy alone. The workspace README section "Stability labels" defines the labels.
  The SciPy adapters are Python only: `scipy_minimize`, `scipy_differential_evolution`, `ScipyMinimizeOptions`,
  `ScipyDifferentialEvolutionOptions`, and the `solve` values `scipy-minimize` (the default) and
  `scipy-differential-evolution`. Their docstrings, the `solver` parameter of `solve`, and the README section
  "Choose a solver" carry the marker. DesignOptRs has no SciPy adapter. It fills these roles with its native `sqp` and
  `differential-evolution` solvers, and its default point solver is the native `sqp`.
- Requirements: Python 3.12 to 3.14, `designoptpy-core`, NumPy, SciPy 1.12 or later, and Matplotlib 3.11 or later.
- Limits: only the LP and QP solvers certify infeasibility.
- **Breaking:** `SimplexOptions.save_tableau` is replaced by `retain_tableau` (default True) and `history_limit` (default None).
  Before, `save_tableau=False` retained no pivot record. Now `retain_tableau=False` keeps the records without tableaus (`SimplexIteration.tableau=None`),
  and `history_limit` keeps only the newest records with their absolute iteration numbers (`0` keeps none). Pivots, counts, and results do not change.
  The final stationarity check solves its LP with `retain_tableau=False` and `history_limit=0`.
- `simplex` and `optimization_linear_programming` return the evidence that decided the status. `LinearProgrammingResult` gains
  `inequality_multipliers` and `equality_multipliers` (caller units, supplied rows), `dual_lower_bound` and `duality_gap` (caller units),
  `dual_certificate` (`SimplexDualCertificate`, internal units, also when it failed), `unbounded_ray` (status `UNBOUNDED`),
  `infeasibility_certificate` (`InfeasibilityCertificate`, status `INFEASIBLE`), and `infeasibility_candidates` (zero to two
  `InfeasibilityCandidate` records with their verdicts and `stationarity_residual`). Every field defaults to unavailable, so other constructors stay valid.
  Before, the solver verified certificates and rays internally and returned only slacks and phase statuses. Statuses do not change.
- `solve_quadratic_program` and `optimization_quadratic_programming` return the final convex certificate as
  `QuadraticProgrammingResult.optimality_certificate` (`QuadraticOptimalityCertificate`: `primal_feasible`, `minimum_change_bound`,
  `duality_gap`, `dual_lower_bound`, `certified`). It is present whenever the check ran, also when it rejected the candidate.
  Before, the check returned only a message. Statuses and messages do not change.
- Add `verify_constrained_stationarity`, the public first-order stationarity check of one constrained design, with the records
  `StationarityEvidence` (verdict, descent rate, threshold, LP direction, directional derivative, activity masks, LP result, derivative counts)
  and `ConstraintLinearization` (point, objective gradient, inequality and equality Jacobians). Constrained results gain `stationarity_evidence`,
  the evidence of the final check of SLP, SQP, MMA, and the penalty and barrier methods. Before, the check and its evidence were private and only
  the status change was visible. Verdicts, statuses, and counts do not change.
- `MmaIteration` gains `positive_coefficients`, `negative_coefficients`, and `constant`: the reciprocal coefficients `p`, `q`, and `r` of the
  objective row and the inequality rows that produced the step (zero columns for fixed coordinates; None when every coordinate is fixed).
  Before, the records kept only the asymptotes, move bounds, and subproblem. Results, counts, and statuses do not change.
- The `history_limit` of `SlpOptions`, `SqpOptions`, `MmaOptions`, `AugmentedLagrangianOptions`, and `PenaltyOptions` accepts `0`,
  which keeps no record. Before, only a positive cap was valid. SLP, SQP, MMA, and the penalty methods now count completed iterations
  themselves and pass the record of each iteration to `stop_callback`, as the augmented Lagrangian already did, so `n_iterations` and the
  callback do not depend on the history. Results, counts, and statuses do not change.
- `SlpOptions`, `SqpOptions`, and `MmaOptions` gain `retain_evaluations` (default True): each record's `evaluation` holds the
  `ObjectiveEvaluation` of its point from the objective call that produced `objective_value`, at no extra row. Before, `evaluation` was always None.
  Results, counts, and statuses do not change.
- `SlpOptions`, `SqpOptions`, and `MmaOptions` gain `retain_derivatives` (default True): `SlpIteration`, `SqpIteration`, and `MmaIteration`
  gain `linearization` (`ConstraintLinearization` at the design before the iteration), and `SqpIteration` gains `curvature_matrix`, the step-model
  matrix before the diagonal shift. False stores None there and in the MMA `positive_coefficients` and `negative_coefficients`, and SLP then solves
  its default elastic LPs with `retain_tableau=False`. Results, counts, and statuses do not change.
- `AugmentedLagrangianOptions` and `PenaltyOptions` gain `retain_inner_results` (default True). False stores `inner_result=None` in
  `AugmentedLagrangianIteration` and `PenaltyIteration`, whose field type becomes `OptimizationResult | None`. Results, counts, and statuses do not change.
- Add `AugmentedLagrangianResult`, the result of `augmented_lagrangian` on every path. It keeps the final `inequality_multipliers` and
  `equality_multipliers`, and the `stationarity`, `stationarity_threshold`, and `complementarity` of the last completed outer iteration,
  independent of `history_limit`, `history_stride`, and `retain_inner_results`. Before, these values existed only in the last retained record.
- **Breaking:** `convergence_function` of the local gradient methods (steepest descent, conjugate gradient, quasi-Newton, modified Newton)
  and of SLP, SQP, and MMA receives one `ConvergenceState` (iteration, both designs, both objectives, tolerance, residuals).
  Before, it received only scalars: `(previous, next, iteration)` or `(previous, next, constraints, iteration, tolerance)`.
  Update a criterion `f(previous, next, ...)` to `f(state)`. `ConvergenceFunction` in `designoptpy.point.results` is the one rule type; the
  private aliases of both old forms are removed. The default rule and every status do not change.
- Result-signal change: the elastic LP of SLP bounds each elastic variable above by twice the largest magnitude of its linearized residual
  in the move box. Before, the elastic variables had no upper bound. An objective slope just above the penalty weight then left an elastic
  column a reduced cost of about `-5e-12` from rounding, the simplex dual certificate could not bound that gain, and SLP stopped with
  `NUMERICAL_ERROR`. Example: `min x0 + x1` subject to `x0**2 + x1**2 <= 2` and `x0 = x1` on `[-3, 3]**2` from (0.5, 0.5) stopped at
  iteration 1 and now converges to (-1, -1). The bounds keep every optimum of the elastic LP. Each elastic LP has one more tableau row per
  elastic variable, and on an LP with several optimal steps the changed pivot path can return another of them. A variable stays unbounded
  above, as before, when its bound or its bound times its LP cost overflows the float64 range. The simplex scales a bounded column by its
  bound, so such a bound would make the simplex raise `ValueError` for its objective scaling. A supplied `linear_solver` receives the
  bounded program.
- `simplex` converts its dual multipliers to caller units with binary mantissas and exponents, so a representable multiplier no longer
  overflows in an intermediate product (`2 * 1e308 / 1e308` gave infinity). A multiplier family with a caller-unit value outside the
  float64 range is now `None`, as documented, instead of infinite. Statuses do not change.

The [README](README.md) states the problem, the solver choices, the result signals, and the solver option defaults.

### Performance work from the audit of 2026-11-11

These entries come from the performance audit of 2026-11-11 and its update of 2026-11-13.

- SciPy adapters: `ScipyMinimizeOptions` and `ScipyDifferentialEvolutionOptions` have the new option `reuse_constraint_residuals` (default `True`).
  Before, each SciPy group request ran the constraint callbacks again, so a `combined` callback ran twice per design, and repeated designs ran again.
  Now the adapter keeps the residuals of the last `2 * n_variables + 2` designs, keyed by the exact design bits, and answers a repeated request from them.
  The stationarity check after a SciPy success reads its base residuals from the same store.
  The reuse assumes a deterministic model; `False` restores a callback run for every request.
  Result-signal change: `counts.constraints` and `counts.constraint_batches` decrease; designs, objectives, and statuses of a deterministic model do not change.
  In a four-variable problem with one combined callback, the constraint rows fell from 107 to 44 (SLSQP), 331 to 169 (trust-constr), 1174 to 50 (COBYQA), and 2010 to 962 (differential evolution).
  A finite evaluation budget therefore lasts longer, so a budget stop can occur later.
- `scipy_differential_evolution` accepts `scipy_options={"vectorized": True}` (default `False`, serial).
  Before, `ScipyDifferentialEvolutionOptions` rejected it. Now the adapter sends the members of each generation to the objective and to each constraint group as one batch of design rows.
  An empty batch calls no callback, and the polishing step still sends single designs. The adapter passes `updating="deferred"` unless `scipy_options` sets `updating`.
  Tradeoff (solution quality): SciPy then updates the population once per generation, so the search path, the result, and the generation count differ from the serial run with the same seed.
  Under an evaluation budget, the budget admits or denies a whole generation batch. In a four-variable constrained Rastrigin run, the run time fell from 1.75 s to 0.15 s.

- New option `evaluation_batch_size` (default `1`) in `LocalOptions`, `LimitedMemoryBFGSOptions`, `TrustRegionOptions`,
  `LeastSquaresOptions`, and `DerivativePolicy`, and the new keyword `batched` (default False) of `finite_difference_gradient`,
  `finite_difference_jacobian`, `finite_difference_hessian`, and `finite_difference_gradient_and_hessian`.
  The option is the largest number of finite-difference probe rows in one callback call.
  The default `1` keeps one callback call with one design vector per probe: `2 n` calls per gradient or Jacobian and about `2 n**2` per Hessian.
  `None` sends all probe designs of one sweep in one call, with the same weights and the same summation order.
  An integer `k >= 2` cuts each sweep into consecutive calls of at most `k` rows, and the evaluation budget admits each call on its own.
  A callback that treats its rows independently gives the same derivatives and the same run; only the batch counts fall.
  In a 20-variable gradient through `ObjectiveEvaluator`, one sweep in one call took 1.0 ms instead of 5.2 ms.
  Tradeoffs of large calls: an evaluation budget admits or denies a whole call, so a run near its row limit can stop before it spends the remaining rows (the status stays `MAX_EVALUATIONS`).
  A callback whose batch arithmetic differs at rounding level gives other last bits, and a callback that accepts only one design per call needs `1`.
- New solver derivative options. `gradient_relative_points`, `hessian_relative_points`, and `jacobian_relative_points` (default None) select a
  general stencil of `designoptpy.core.numdiff` with integer offsets: gradient and Hessian offsets in `LocalOptions` and `TrustRegionOptions`,
  gradient offsets in `LimitedMemoryBFGSOptions`, Jacobian offsets in `LeastSquaresOptions`, and all three in `DerivativePolicy` (SLP, SQP, MMA).
  The solver passes its step, step mode, `typical_x`, bounds, row cap, and known value at the design, and evaluates every row through its counted evaluator.
  `use_relative_step_size` (default True) in the same records selects absolute steps `h_i = step_i` with False, for every finite-difference derivative of the solver.
  `LeastSquaresOptions` and `DerivativePolicy` gain `typical_x` (default `1.0`); their steps stay scalar, and `typical_x_i >= max(|lower_i|, |upper_i|)` gives
  the constant step `step * typical_x_i` inside finite bounds. Before, the solvers used only the nominal three-point or two-point stencils with relative steps.
  The defaults keep every run unchanged. Offsets that meet the two-point stencil, the two-probe mixed formula, or `hessian_from_gradient` raise `ValueError`.
  Modified Newton shares the Hessian sweep for the gradient only when the gradient and Hessian offsets are equal.
  The final stationarity check of SLP, SQP, MMA, the penalty method, and the SciPy adapter keeps the nominal three-point stencil but uses the step mode,
  `typical_x`, and row cap of the policy; `reuse_final_derivatives` applies only without offsets.
  Tradeoff: a wider stencil costs more rows per derivative, and the step defaults do not depend on the stencil, so set the step to match it.
  Limit: the public `finite_difference_*` functions keep their relative `relative_step`; use `designoptpy.core.numdiff` for absolute steps outside a solver.
- New switch `retain_derivative_records` (default False) in `LocalOptions`, `LimitedMemoryBFGSOptions`, `TrustRegionOptions`, `LeastSquaresOptions`,
  `SlpOptions`, `SqpOptions`, and `MmaOptions`, and new iteration record fields `gradient_record` (`GradientIteration`, `SlpIteration`, `SqpIteration`,
  `MmaIteration`), `hessian_record` (`NewtonIteration`, `TrustRegionIteration`, `SqpIteration`), `jacobian_record` (`GaussNewtonIteration`,
  `LevenbergMarquardtIteration`), and `constraint_jacobian_record` (`SlpIteration`, `SqpIteration`, `MmaIteration`), each a
  `designoptpy.core.numdiff.DerivativeResult` or None. With the switch, each record keeps the evaluated probe designs, their outputs, the offsets,
  the requested steps, and the row count of each finite-difference derivative that the iteration computed. Before, the iteration records kept no probe evidence.
  A field is None for a callback derivative, `hessian_from_gradient`, BFGS curvature, and a reused derivative of an unchanged design.
  The switch is independent of `retain_derivatives` and of history thinning. Tradeoff: about `2 n` rows per gradient record and `2 n**2` per Hessian record.
- `finite_difference_jacobian` copies the base value and each probe output before its next callback call.
  Before, a callback that wrote every output into one reused array overwrote the earlier probe values, and the Jacobian came out zero.
  Callbacks that return a new array for each call give the same derivatives as before.
- New field `ScipyMinimizeOptions.derivative_policy` (default `DerivativePolicy()`): the steps, step mode, `typical_x`, and row cap of the stationarity check after a SciPy success.
  Before, the check always used the default steps with one probe per call. The default keeps that behavior.
- New option `two_probe_mixed_derivatives` (default False) in `LocalOptions` (modified Newton), `TrustRegionOptions`, and `DerivativePolicy` (SQP),
  and the new keyword `two_probe_mixed` (default False) of `finite_difference_hessian` and `finite_difference_gradient_and_hessian`.
  Before, every mixed entry of two central variables used four corner probes, so an interior Hessian cost `2 n**2` objective rows.
  With the option, the entry comes from two corners and the four diagonal probes, `n**2 + n` rows; a pair with a one-sided stencil keeps the corners.
  In a 6-variable Rosenbrock run of modified Newton with an analytic gradient, the objective rows fell from 1481 to 941 with the same 18 iterations and status.
  Tradeoff: the truncation error gains `h_i h_j f_iijj / 4` and the worst-case rounding error is about three times larger, so iterates and statuses can change.
- Interface change: the `LineSearch` contract of steepest descent, conjugate gradient, quasi-Newton, modified Newton, and the SQP `line_search_function`
  is now `(scalar, point, direction, maximum_step, *, starting_value, directional_derivative) -> LineSearchResult`.
  Before, a custom search received only the four positional inputs, so an Armijo search evaluated the start again and estimated a gradient by finite differences, `2 n + 1` rows per search.
  The solvers now pass the value and the slope that they already hold, and `functools.partial(backtracking_search, bounds=problem.bounds)` plugs in directly.
  A custom search must accept the two keywords. Default runs do not change.
- `SqpOptions.line_search_options` now takes `GoldenSectionOptions` (default) or `BacktrackingOptions`; its type selects the merit search.
  The Armijo search uses the one-sided directional derivative of the L1 merit from the gradient, the Jacobians, and the residuals of the iteration, so a feasibility-restoring step that raises the objective is still a descent step.
  With analytic derivatives and `use_bfgs=True` on a two-variable problem with a circle constraint, the objective rows fell from 72 to 16 (7 to 6 iterations, same status).
  Tradeoff: Armijo accepts the first sufficient decrease and does not minimize along the line, so steps, iteration counts, and statuses can differ from the golden-section default.
- New option `LocalOptions.inverse_update_form` (default `"product"`) and keyword `form` of `bfgs_inverse_update`.
  Before, every quasi-Newton update formed `(I - rho s y.T) H (I - rho y s.T)` with two dense matrix products, `O(n**3)` work.
  `"rank-two"` evaluates the equal expanded formula with one matrix-vector product and outer products of the scaled step `s / (s.T y)`, so no `rho**2` is formed.
  One update of a 200-variable matrix took 0.28 ms instead of 1.6 ms.
  Tradeoff: the rounding differs, so iterates can differ in the last bits, and at extreme magnitudes the finiteness guard and `update_applied` can differ.
- New function `bfgs_inverse_update_with_record` (keyword `include_terms=False`) and record `BfgsInverseUpdateRecord`.
  Before, `bfgs_inverse_update` returned only the matrix and an application flag, so a skipped update had no reason.
  The record holds `applied`, `skip_reason` (`"no-change"`, `"curvature"`, or `"nonfinite"`), `curvature`, `curvature_threshold`, and, on request, the three terms of the rank-two formula.
  `bfgs_inverse_update` now returns the matrix and `record.applied` of the new function. Tradeoff of `include_terms=True`: three more `n x n` matrices, and `O(n**2)` extra work for `form="product"`.
- Result-signal change: the curvature test of `bfgs_inverse_update` is `not curvature > threshold` instead of `curvature <= threshold`, as in DesignOptRs.
  The two tests differ only for a NaN threshold `t * (norm(y) * norm(s))`: `t = 0` with a product of norms above the float64 range, or a product `inf * 0` when one norm overflows and the other underflows to zero.
  Before, such an input with zero curvature `y @ s` raised `ZeroDivisionError`, and with a nonzero curvature the update ran and the finiteness check decided the flag, so the update was often applied.
  Now the update is skipped with `skip_reason="curvature"` and `applied=False`, or with `"no-change"` for a zero step, because the relative guard cannot be evaluated.
  The norms and the curvature are computed without overflow warnings. Ordinary magnitudes give the same matrices and flags as before.
- New result fields `GradientOptimizationResult.projected_gradient_norm` and `LeastSquaresResult.gradient_norm` (default `None`).
  Before, the final stationarity measure existed only in messages and retained records.
  Steepest descent, conjugate gradient, quasi-Newton, modified Newton, limited-memory BFGS, trust region, Gauss-Newton, and Levenberg-Marquardt now report the infinity norm of the projected gradient at the returned design,
  or `None` when they computed no gradient at exactly that design (for example `MAX_ITERATIONS` after a moving step). The value does not depend on history retention.
  `solve(..., return_best_feasible=True)` sets `projected_gradient_norm` to `None` when it selects another design. No existing value changes.
- New result type `TrustRegionResult` (a `GradientOptimizationResult`) with `final_radius`, returned by `trust_region`.
  Before, the radius existed only in retained `TrustRegionIteration` records, so a thinned history or `max_iterations=0` lost it.
  `final_radius` is the radius of the next trial: `initial_radius` without a completed trial, else `next_trust_radius` of the last completed trial, also after `STOPPED`.
- New result type `LevenbergMarquardtResult` (a `LeastSquaresResult`) with `final_damping`, returned by `levenberg_marquardt`.
  Before, the damping existed only in retained `LevenbergMarquardtIteration` records.
  `final_damping` is the damping of the next trial: `initial_damping` without a completed trial, else `next_damping` of the last completed trial.
  A stop request reports the `next_damping` of the stopped trial. No other control flow changes.
- New option `retain_history` (default True) in `GoldenSectionOptions` and `BacktrackingOptions`, and new `LineSearchResult` fields
  `accepted_trial`, `accepted_evaluation`, and `n_evaluations`; `last_rejected_trial` is now a stored field.
  Before, the acceptance evidence existed only in the trace: `last_rejected_trial` was a property of `iterations`, and no record named the accepted trial or the call count.
  The built-in searches now fill these fields also with `retain_history=False`, which returns `iterations == ()` with unchanged steps, decisions, and calls.
  `golden_section_search` and `backtracking_search` also accept an `ObjectiveEvaluator`; an accepted search then returns the `ObjectiveEvaluation` of its accepted design.
  A custom search that returns only a trace keeps its `last_rejected_trial`, which the record derives from `iterations` as before.
- New options `retain_derivatives`, `retain_line_search`, and `retain_evaluations` (default True) in `LimitedMemoryBFGSOptions`, with the meaning of the `LocalOptions` switches.
  Before, every L-BFGS record copied the stored curvature pairs, the gradient, the direction, the Armijo search, and a decomposition record.
  With the switches off, the records keep empty arrays or None, and a 200-variable, 55-iteration run kept 0.18 MB of history arrays instead of 1.94 MB.
  Results, counts, and statuses do not change. The working memory stays `O(m * n)`; the records still keep the designs.
- New option `first_derivative_stencil` (default `"three-point"`) in `LocalOptions`, `LimitedMemoryBFGSOptions`, `TrustRegionOptions`, `LeastSquaresOptions`,
  and `DerivativePolicy`, the new keyword `stencil` of `finite_difference_gradient` and `finite_difference_jacobian`, and the constant `TWO_POINT_GRADIENT_STEP` (`sqrt(eps)`).
  Before, every numerical first derivative used a three-point stencil with two probes per free variable.
  `"two-point"` uses a one-sided difference with one probe per free variable. The final stationarity checks and the Hessians keep three-point stencils.
  Modified Newton takes the gradient from its Hessian stencil, at equal `gradient_step` and `hessian_step`, only for `"three-point"`; with `"two-point"` it makes its own gradient sweep.
  With the matching step, SLP on a three-variable problem with a sphere constraint fell from 129 to 81 objective rows and from 130 to 82 constraint rows, with the same 16 iterations and status.
  Tradeoff: the truncation error grows from `O(h**2)` to `O(h)`, so iterates, counts, and statuses near a tolerance can change.
- New option `adaptive_initial_step` (default False) in `LocalOptions` (steepest descent and conjugate gradient) and `LimitedMemoryBFGSOptions`.
  Before, every line search started at the fixed `initial_step`, so a search along an unscaled gradient spent contraction rows until the trial was short enough.
  With the option, steepest descent and conjugate gradient start each later search at `t_previous * slope_previous / slope`, and L-BFGS starts a search with an empty memory at `min(1, 1 / ||d||_2)`.
  On a three-variable scaled quadratic with a quartic term, 300 steepest-descent iterations fell from 6325 to 4814 objective rows and conjugate gradient from 221 to 207, with the same final values; L-BFGS rose from 72 to 98 rows on the same problem.
  Tradeoff: the sampled steps and the selected steps change, so paths, counts, and statuses can change, and a start that is too short can cost rows.
- New function `objective_change_within_tolerance(previous, current, *, absolute_tolerance=1e-6, relative_tolerance=0.0)` and new option
  `objective_relative_tolerance` (default `0.0`) in `LocalOptions` (steepest descent, conjugate gradient, quasi-Newton, modified Newton),
  `SlpOptions`, `SqpOptions`, `MmaOptions`, and `PenaltyOptions`.
  Before, the objective-change stop rule was absolute only: `abs(f_current - f_previous) <= tolerance`.
  The rule now passes when the change is at most `tolerance + objective_relative_tolerance * max(|f_previous|, |f_current|)`, so a stop can follow the objective magnitude;
  with `tolerance=0`, a positive rescaling of the objective does not change the decision.
  A positive relative tolerance compares the change and the allowance after division by that magnitude, so values near the float64 limit cannot pass through `inf <= inf`.
  The zero default keeps the absolute rule bit for bit, so no result changes. A custom `convergence_function` still receives only the absolute tolerance.
- New keyword `relative_tolerance` (default `0.0`) of the population criterion `best_objective_change`.
  Before, it compared the best objectives of successive generations with an absolute tolerance only.
  It now applies the rule of `objective_change_within_tolerance`; select it with `convergence_function=best_objective_change` and both tolerances in `convergence_options`.
  An invalid `relative_tolerance` raises `ValueError` also in the first generation. The zero default gives the same decisions as before.
  The default criterion of a one-member population stays absolute.
- New option `LevenbergMarquardtOptions.spectral_steps` (default False).
  Before, every trial stacked `[J_F; sqrt(damping) I]` and solved it with `lstsq`, also after a rejected trial with the same Jacobian.
  With the option, one singular-value decomposition per linearization gives every damped step through the filter factors `s / (s**2 + damping)`,
  formed as `(s / t) / t` with `t = hypot(s, sqrt(damping))`, with the rank rule of `lstsq`.
  For a 400-by-60 Jacobian a trial after a rejection took 0.02 ms instead of 2.3 ms; the decomposition costs about 5 ms, two augmented solves.
  Tradeoff: the step is the same in exact arithmetic only, so a borderline acceptance or damping update can change, and results at extreme scales can differ beyond rounding.
- New option `hessian_from_gradient` (default False) in `LocalOptions` (modified Newton) and `TrustRegionOptions`.
  Before, a missing Hessian always came from the objective stencil, about `2 n**2` objective rows, also when the caller supplied an analytic gradient.
  With the option, the Hessian is the symmetrized three-point difference of `gradient_function`: two gradient calls per free variable and no objective row.
  `counts.gradient` then includes these gradient calls. The option without `gradient_function`, or with `hessian_function`, raises `ValueError`.
  Modified Newton on 6-variable Rosenbrock with an analytic gradient fell from 1481 to 185 objective rows with the same 18 iterations and status.
  Tradeoff: the Hessian has other truncation and rounding errors, so iterates, counts, and statuses can change.
- Result-signal change: the final stationarity check of SLP and SQP reuses the objective gradient and the constraint Jacobians of the last iteration
  when the run ends at exactly that design, for example after a zero step (decision LEV-18).
  Before, the check estimated them again: two objective rows and two rows of each constraint callback per free variable, or one analytic gradient and Jacobian call.
  Now such a run makes no derivative rows in the check, and `counts.gradient` is one lower; on a two-variable problem with two constraint callbacks the rows fell by 4 objective and 8 constraint rows.
  For a deterministic model the verdict is the same. Under an evaluation budget, a check that a new estimate would exceed can now complete.
  The new options `SlpOptions.reuse_final_derivatives` and `SqpOptions.reuse_final_derivatives` (default True) turn the reuse off for a model that can change between calls.
  The reuse needs the three-point `first_derivative_stencil`, the stencil of the check.
- New option `retain_derivatives` (default True) in `TrustRegionOptions` and `LeastSquaresOptions` (Gauss-Newton and Levenberg-Marquardt).
  Before, every trial record copied the Hessian or the Jacobian, also a rejected trial that reused the matrix of the previous record.
  With the option off, the records keep empty gradient, step, and Hessian or Jacobian arrays. Results, counts, and statuses do not change.
- New option `GoldenSectionOptions.reuse_bracket_point` (default False).
  Before, sectioning always evaluated two new interior samples and ignored the interior middle sample of the bracket.
  With the option, the middle sample is one sectioning point and one new sample divides the larger subinterval at the golden fraction, one objective call fewer per search.
  Each later reduction places its new sample beside the retained sample in the same way, so a middle at any position keeps the minimizer inside the interval.
  On four-variable Rosenbrock over 60 iterations, steepest descent fell from 1090 to 1041 objective rows, quasi-Newton from 564 to 544, and modified Newton from 765 to 759, with the same statuses.
  Tradeoff: the sampled and selected steps change, so iterates, counts, and statuses can change.
- Result-signal change: `augmented_lagrangian` reuses known observations (decision LEV-17), with the new option `AugmentedLagrangianOptions.reuse_observations` (default True).
  Before, every inner solve evaluated its start, the accepted design whose values the outer loop held, and the outer loop evaluated the returned design again after the inner solver had evaluated it.
  Now an observation memo of each inner solve answers both, and any repeated design, without a callback; a batched request sends only its unknown rows, and a request without rows gets empty values without a callback.
  `AugmentedLagrangianIteration.reused_rows` counts the served rows. On a two-variable problem with a circle constraint, the objective rows fell from 223 to 213 and the constraint rows from 220 to 210 over 5 outer iterations, with the same result.
  Under an evaluation budget a run can stop later. The reuse assumes a deterministic model with row-independent callbacks; set the option False for a model that can change between calls.
  `penalty_barrier` does not reuse observations yet; its subproblems evaluate every request.

- `MmaOptions.newton_system` (default `'full'`, the present system) selects the linear system of each interior-point Newton step of the MMA subproblem.
  Before, every step assembled and LU-solved the dense (n + m)-square reduced system.
  `'schur'` eliminates the larger diagonal block and solves the positive definite `min(n, m)`-square Schur complement with a Cholesky factorization, as Svanberg's `subsolv` does.
  The work per step falls from `O((n + m)**3)` to `O(min(n, m)**2 * max(n, m))`, for n free variables and m subproblem rows.
  With one BLAS thread, one `mma_subproblem` solve with 300 variables and 20 rows took 0.021 s instead of 0.093 s, and one with 20 variables and 300 rows took 0.047 s instead of 0.248 s.
  Systems with only a few variables and rows gain nothing.
  Tradeoff: the Newton direction is the same in exact arithmetic, but the rounding differs.
  Subproblem iterates, Newton step counts, `residual_norm`, and the outer designs can change in the last digits, and a subproblem `success` can change in a borderline case.
  The default path now writes the two diagonal blocks by index instead of through `np.diag` temporaries; its results are bit-identical. 
- `SqpOptions.reuse_observations` (default True) answers two requests from observations at exactly the same design.
  Before, SQP evaluated the accepted line-search endpoint again after the merit search had evaluated it as its last trial, and the numerical Hessian stencil evaluated its center, the current design, again.
  Now the endpoint takes the objective value and residuals of the last merit trial when that trial equals it, and the Hessian stencil starts from the held objective, or the Lagrangian formed from the held objective and residuals.
  Iterates and statuses are unchanged for a deterministic model. False restores the fresh evaluations for a model that can change between calls.
  Result-signal change: `counts.objective`, `counts.constraints`, and the batch counts drop by up to two objective rows and two rows per constraint callback per iteration, so a run under an evaluation budget reaches the budget later.
  In a run with 3 variables, the objective rows fell from 77 to 73 and the constraint rows from 118 to 112.
- `SimplexOptions.save_tableau` (default True, the present behavior) selects whether `simplex` retains one `SimplexIteration`, with its full tableau, per pivot.
  Before, every pivot tableau was always retained, so one solve kept about `pivots * rows * columns` numbers.
  False retains no pivot records: `history` is empty, while `n_iterations` and the shared pivot budget still count every pivot. The pivots, the result, and every status do not change.
  With False, 10 programs with 30 variables and 20 rows took 0.140 s instead of 0.219 s, and 4 programs with 60 variables and 40 rows took 0.069 s instead of 0.184 s.
  The final stationarity check of the constrained methods exposes no pivot history, so it now always solves its LP with `save_tableau=False`; its statuses and values do not change.
  Interface change: `StationarityOptions.simplex_options` is replaced by `simplex_max_iterations` (default 100), `simplex_tolerance` (default `1e-10`), and `simplex_pivot_rule` (default `"dantzig"`), the `SimplexOptions` defaults.
  A `SimplexOptions` record carried `save_tableau`, which the check could not use. The default check does not change.
  Each pivot also no longer copies the tableau once more for its internal snapshot.
  `retain_tableau` and `history_limit` later replaced `save_tableau` (see the **Breaking** entry above).
- `PatternSearchOptions.batch_poll` (default False) evaluates each complete poll in one callback batch. It requires `complete_poll=True`.
  Before, every poll row was one callback call, also when the complete poll evaluated all rows anyway.
  A deterministic row-wise model gives the same values, accepted rows, and row counts; in a run with 12 variables the objective calls fell from 4801 to 201 and the time from 1.50 s to 0.83 s.
  Tradeoff: the batch counts drop, and a problem `evaluation_budget` denies the whole poll batch instead of the first row beyond the budget, so the rows evaluated before a budget stop can differ.
  The poll now also reads the merit and the constraint values without building evaluation records, and it computes the feasibility and violation of each design once; results are bit-identical.
- `NelderMeadOptions.rank_check_interval` (default 1, the present test before every update) sets how often Nelder-Mead tests its simplex for rank loss.
  The test is one singular value decomposition, `O(d**3)` work for d free coordinates, while an ordinary update costs `O(d**2)`.
  With k > 1 the test runs at the first update, every k updates, and after every shrink or rebuild. A run with 30 variables and 500 updates took 0.308 s with k = 10 instead of 0.393 s.
  Tradeoff: a degenerate simplex can be detected up to k - 1 updates later, so the trajectory and the operation history can differ. The statuses keep their meaning.

- `BayesianOptions` has the new option `acquisition_gradient` (default `"finite_difference"`, the old behavior).
  Before, the built-in SLSQP acquisition search always let SciPy estimate each gradient by forward differences,
  with `n_variables + 1` single-design acquisition calls per gradient.
  With `"analytic"`, the search uses the exact gradient of expected improvement or probability of improvement through the
  Gaussian-process prediction, and one batched call scores the optimized candidates.
  It requires a built-in acquisition, the built-in SLSQP search, and a `GaussianProcess` model.
  In a six-iteration run with 30 trial starts, the run time fell from 1.6 s to 0.84 s for two variables and from 4.0 s to 1.3 s for five variables.
  Tradeoff: candidates, scores, and seeded runs can differ from the default in low-order digits, and then in the evaluated designs.
- `pareto_hypervolume` has the new keyword `options` with the new record `HypervolumeOptions`, and `ParetoSearchOptions` has the new
  field `hypervolume_options`. The mapped Pareto workflow uses the same options for its fresh hypervolume recheck.
  Before, the exact hypervolume always recomputed every cross-section of the slicing from all rows of its prefix.
  `remove_contained_rows=True` removes contained boxes from every cross-section and reuses an unchanged cross-section measure.
  `incremental_three_objective_sweep=True` updates the three-objective cross-section area box by box (dimension sweep).
  Both are off by default, and the default value stays bit-identical.
  Measured on random rows in the unit cube: three objectives and 300 rows 10 ms -> 0.4 ms with the sweep;
  four objectives and 120 rows 214 ms -> 2.4 ms with both options.
  Tradeoff: the value can differ in the last bits, so a target decision at the boundary can change.
  With row removal, a contained box adds no thin slice, so such an input can give a value where the default gives `None`.
  The sweep gives `None` when an area term with positive factors, or a slice product, falls below the normal float64 range.
- `ParetoSearchOptions` has the new option `skip_infeasible_objectives` (default `False`, the old behavior).
  Before, Pareto search always evaluated the objective of every design, although ranking, selection, and the archive read only
  the violation of an infeasible design. With `True`, it evaluates the constraints first and the objective only at the feasible designs.
  The objective rows of infeasible designs are `NaN` in the population records, and `counts.objective` counts only the evaluated rows.
  In a seeded 20-generation run with 60 members and about a third of the designs infeasible, the objective rows fell from 1260 to 854,
  with the same designs, survivors, and archive. The option requires a row-independent objective callback.
  Tradeoff: a budget can deny another batch, a non-finite objective at an infeasible design no longer raises, the callbacks run
  constraints first, and a `stop_callback` that reads the unavailable rows can stop in another generation.
- `GaussianProcess.fit` has the new keyword `likelihood_gradient`, and `BayesianOptions` has the new option of the same name
  (default `"finite_difference"`, the old behavior). Before, the likelihood search always estimated its gradient by forward differences,
  with four likelihood evaluations per gradient, each with a new distance matrix and a factorization.
  With `"analytic"`, the fit computes the squared distances once and passes the exact profile-likelihood gradient.
  Measured: 100 rows and four variables 51 ms -> 26 ms per fit, 200 rows and six variables 222 ms -> 100 ms, with the same likelihood
  to six digits. Tradeoff: the fitted settings can differ within the optimizer tolerance, so a seeded run can differ from the default.
- `CovarianceMatrixAdaptationOptions` has the new option `reuse_eigendecomposition` (default `False`, the old behavior).
  Before, each CMA-ES generation decomposed the covariance again, although the covariance update of the previous generation had just
  computed its floored eigenpairs. With `True`, the generation reuses these eigenpairs and saves one `O(d**3)` decomposition.
  Measured in 300 generations: 50 variables 1.15 s -> 0.72 s; 10 variables 0.13 s -> 0.12 s.
  Tradeoff: the offspring change at rounding level, so a seeded run can follow another path after many generations.
- `ParetoSearchOptions` has the new option `offspring_sampling` (default `"per_child"`, the old behavior).
  Before, Pareto search built one child at a time with about ten small random and array calls per child.
  With `"batched"`, it draws the tournaments, tie breaks, crossover decisions and factors, mutation masks, and normal steps of all
  children as arrays. The offspring distribution is the same. Measured for 100 children of six variables: 4.9 ms -> 0.14 ms per
  generation; a 25-generation run fell from 200 ms to 86 ms with a similar archive hypervolume.
  Tradeoff: the random stream changes, so seeded runs and `initial_rng_state` replays differ from the default.

- Mapped workflows: `optimize_quantities_of_interest`, `optimize_quantities_of_interest_pareto`, and `optimize_performance_score`
  accept `response_cache_size` (default 1). Before, the response cache kept only the latest free-coordinate request matrix.
  Now it keeps the latest `response_cache_size` distinct request matrices and evicts the least recently used one. Only an identical matrix reuses a response.
  Reason: a gradient solver differentiates the objective and then the constraints over the same probe designs, so each constraint probe missed the latest-only cache.
  In a four-variable run with one constraint, size 9 (`2 * n_free + 1`) lowered the model rows from 53 to 28 (`scipy-minimize`),
  from 134 to 106 (`sqp`), and from 279 to 150 (`slp`). The designs, objectives, and statuses stayed the same.
  The default keeps the present behavior. A larger size assumes a deterministic mapping. It lowers `number_of_evaluations`,
  keeps fewer records in `evaluations`, and can make `final_evaluation` an earlier record of the same design.
- Animations: `AnimationOptions.pause_between_frames` now pauses only the interactive step, `AnimationController.set_frame`,
  which slider changes and explicit calls use. Before, every frame update paused, also in still-image export, animation export,
  and timer playback. An export with the option on (the default of `plot_point_line_search_progress`) then waited
  `1 / frames_per_second` seconds per frame, and timer playback ran at about half the requested rate. Playback now runs at the requested rate.
  Playback and exports also no longer request an extra canvas redraw per frame, and the slider synchronization no longer requests its own redraw.
  On the Agg canvas, an eight-frame six-panel animation rendered 11 instead of 27 times for the still images and 19 instead of 36 times for the GIF.
  The exported files were byte-identical. With the pause on, the GIF export took 2.9 s instead of 8.1 s.
- Animations: `AnimationController.save` publishes the staged animation file through `designoptpy.core.io.rename_staged`.
  On Windows, a rename that a virus scanner or the search indexer refuses for a short time is retried for up to 1.91 s.
  Before, one such refusal made the export fail. Other systems and other errors keep the single rename.
- Plots: `plot_results`, `plot_point_optimization_results` (without `constraint_function`), and `plot_constraint_optimization_progress`
  draw the constraint boundaries from the constraint values of the merit batch of the contour grid. Before, the merit evaluated the
  constraint callbacks on the grid, and the boundaries evaluated them again on the same rows. Each constraint callback now runs once
  per grid row: 10,000 instead of 20,000 rows at the default resolution of 100. The figures are identical for deterministic callbacks.
  A noisy or stateful constraint callback now shows the observation that entered the merit. Solver counts do not change.
- Plots: `plot_population_progress` with the generic panels evaluates the objective contour grid of a two-variable problem once.
  The second panel swaps the axes and shows the transposed grid. Before, each panel evaluated its own grid:
  the background now costs 10,000 instead of 20,000 objective rows at the default resolution of 100.
  The figure is identical for a deterministic objective that evaluates each row independently.
- `FeasibleStartOptions.stationarity` (default `StationarityOptions()`, the present check) sets the first-order check
  of the continuous SLSQP recovery. Before, the recovery always ran the default check of `scipy_minimize`.
  Its verdict only labels `feasibility_result`; the recovered design and the main solve do not depend on it.
  `StationarityOptions(verify=False)` skips two gradient estimates of the recovery objective: in a three-variable run,
  the constraint rows of the workflow fell from 47 to 35. Tradeoff: every SLSQP success then reports CONVERGED in `feasibility_result`,
  so a stall can pass as convergence in that record, and a budget stop can occur later.
- `ActiveSetOptions` has the new options `reuse_working_set_svd` and `cholesky_tangent_step` (both default `False`, the old behavior).
  Before, every active-set iteration factored the working-set rows twice, with one singular value decomposition (SVD) for the tangent basis
  and one least-squares solve for the multipliers, and it always decomposed the reduced Hessian into eigenpairs.
  `reuse_working_set_svd=True` computes the minimum-norm multipliers from the factors of the first SVD, with the same rank cutoff.
  `cholesky_tangent_step=True` solves the reduced Newton system by Cholesky factorization when the LAPACK reciprocal condition estimate
  exceeds `1024 * d * eps` for tangent dimension `d`; every other reduced Hessian uses the eigendecomposition, so flat directions keep their test.
  With one BLAS thread, random convex QPs with 60 variables and 20 rows took 225 ms instead of 414 ms with both options
  (341 ms with the SVD reuse alone, 265 ms with the Cholesky step alone); with 10 variables and 5 rows, 195 ms instead of 239 ms.
  Over 2400 random QPs, no status changed. Tradeoff: the multipliers and steps differ in the last digits, so iteration counts and
  a borderline stationarity, multiplier-sign, or `OPTIMAL` versus `NUMERICAL_ERROR` decision can change.
  The default path now calls the SVD directly with the rule of `scipy.linalg.null_space`; its results are bit-identical.
- Result-signal change: `QuadraticProgram` validation computes one symmetric eigendecomposition of the balanced curvature matrix (decision POINT-37).
  Before, the convexity test took the spectral norm of its rounding allowance `32 * eps * n * ||N||_2` from a singular value decomposition
  and the smallest eigenvalue from a second decomposition of the same matrix. Now the norm is the largest eigenvalue magnitude of the same
  eigenvalues, which equals the spectral norm of a symmetric matrix. Construction with 60 variables took 0.86 ms instead of 1.39 ms,
  and with 120 variables 2.2 ms instead of 5.9 ms; SQP builds one program per iteration. The two norms agree to rounding
  (largest relative difference 1.8e-15 over 20,000 random matrices near the threshold, with no changed verdict),
  so the "not positive semidefinite" `ValueError` can change only for a matrix whose smallest eigenvalue lies within rounding of the threshold.
- Result-signal change: SLP solves the violation-only LP of a steered trial lazily (decision POINT-33).
  Before, every trial at an infeasible design solved a second elastic LP without the objective, the largest possible violation
  reduction, also when the first step already removed the linearized violation. Such a step passes the steering feasibility test
  for every value of that reduction, so the LP result was not used. Now SLP solves it only when a step keeps a linearized violation
  above the constraint tolerance. The steps, penalty weights, iterates, and statuses do not change: nine runs with 4 to 30 variables
  kept identical iterates, while their LP counts fell by 38 to 47 percent (for example 58 to 32 with 12 variables) and their run time
  by about 20 percent. `counts.subproblems` is therefore smaller, and a failure of the unneeded LP no longer stops the run with `NUMERICAL_ERROR`.
  An injected `linear_solver` receives fewer programs.
- `NelderMeadOptions` has the new option `defer_constraint_witness` (default `False`, the old behavior).
  Before, every vertex and trial also ran the nonlinear constraint callbacks, although the default merit gives every constraint term zero weight
  and the search reads only the residuals of the returned vertex. With `True`, the vertices and trials call only the objective, and one
  constraint call at the returned vertex after the search gives its witness, `final_constraints`. `max_evaluations` keeps the rows of that call.
  The option requires an `evaluation` policy with zero penalty constant, multipliers, and merit weights; other policies raise `ValueError`.
  Measured on a four-variable quadratic with one inequality and one equality callback: 276 objective rows and 552 constraint rows
  fell to 276 and 2, with the same design. Under a cap of 400 rows the default stopped with `MAX_EVALUATIONS` after 73 updates, and the
  deferred run converged after 154 updates. Tradeoff: the witness is a new observation, not the batch of the accepted objective value,
  so a noisy or stateful constraint callback can give another verdict, and a constraint callback error at a rejected trial no longer occurs.
- `penalty_barrier` evaluates the original objective with an objective-only evaluator, as SLP, SQP, and MMA do.
  Before, each evaluation of the original objective at the start and at each outer endpoint, and each objective probe of the final
  stationarity check, also ran every nonlinear constraint callback and discarded the residuals, because the original merit gives the
  constraints zero weight. The residuals that the method uses still come from its explicit constraint calls.
  Result-signal change: `counts.constraints` and `counts.constraint_batches` decrease by one row per callback for the start and for each
  outer iteration, and by the objective probes of the stationarity check. Designs, objectives, residuals, and statuses do not change.
  With a quasi-Newton inner solver on a four-variable problem, the constraint rows fell from 1002 to 963; with the default
  differential evolution and five outer iterations, from 20212 to 20206. Under an evaluation budget, fewer rows are spent, so a run
  close to its limit can complete the stationarity check instead of reporting `MAX_EVALUATIONS`.
- `ObjectiveEvaluator` has the new method `evaluate_deferred`. It makes the same callback calls and runs the same penalty and barrier
  policies as `evaluate`, so their errors surface at once, and it returns the merits with a record builder that builds the
  `ObjectiveEvaluation` of one row on request. The line searches of `steepest_descent`, `conjugate_gradient`, `quasi_newton`,
  `modified_newton`, and `limited_memory_bfgs` use it, so with `retain_evaluations` they build the record of the accepted trial only.
  Before, every trial built its record, and the search discarded the records of the rejected trials.
  Values, counts, statuses, and retained records do not change. Measured on a ten-variable quadratic under machine load:
  one retained trial 375 us -> 320 us (unconstrained) and 624 us -> 518 us (one constraint callback); the policies of the
  decomposition still run on every trial, as decided.
- The stationarity check of `scipy_minimize` estimates the objective gradient at the start only when it needs the scale.
  Before, every check after a checked SciPy success first estimated the start gradient, whose only use is the scale
  `max(1, ||pg_0||_inf)` of the threshold `tolerance * scale`. Now the check first tests the returned design with the scale 1.
  The scale is at least 1, so a descent rate within `tolerance` passes for every start gradient.
  Only an optimal linear program with a larger rate estimates the start gradient and compares the rate with the scaled threshold.
  Without a budget, the verdict, the status, the message, and the reported threshold do not change for a deterministic objective.
  Result-signal change: `counts.objective`, `counts.objective_batches`, and `counts.gradient` decrease by one gradient
  (2 objective rows per free coordinate, or one analytic gradient call) for each passing check; the saving of
  `FeasibleStartOptions(stationarity=StationarityOptions(verify=False))` falls by the same amount.
  A validation error of the start gradient, for example a non-finite analytic gradient at the start, no longer occurs when the check passes.
  Under an evaluation budget that admits the check at the returned design but not the start gradient, a passing check now gives
  `CONVERGED` instead of `MAX_EVALUATIONS`. With SLSQP and one constraint callback, the objective rows fell from 54 to 46
  (four variables) and from 205 to 185 (ten variables); trust-constr on ten variables, from 1141 to 1121.
- Population methods: `DifferentialEvolutionOptions`, `GeneticAlgorithmOptions`, and `ParticleSwarmOptions` accept
  `reuse_evaluated_designs` (default False, inherited from `PopulationOptions`). Before, particle swarm evaluated every moved
  position, also an unchanged rounded position; differential evolution skipped only a trial equal to its own target; and the
  genetic algorithm reused only the values of current population rows. With the option on, one store per run maps the exact bits
  of each evaluated design to its first observation. Each evaluation call receives only the new distinct rows, and the other rows take
  the stored merit and constraint excess. The iteration records of the three methods gain `evaluation_origin` (generation and row
  of the original observation), particle swarm and differential evolution gain `evaluation_is_reused`, and
  `PopulationOptimizationResult.reused_design_rows` reports the served row count (None without the store).
  Reason: on integer and mixed-integer domains, projection rounds many trial designs onto designs that the run already evaluated.
  On an all-integer three-variable problem (lattice of 11^3 designs, 20 members, 60 generations), the objective rows fell from 1220
  to 84 (particle swarm), from 366 to 177 (differential evolution), and from 212 to 115 (genetic algorithm), with the same designs,
  values, and statuses. A continuous run gained at most 2 rows. Tradeoff: the reuse is valid only for deterministic,
  row-independent callbacks and a row-independent scalarization policy, because the callbacks receive smaller batches in another
  composition. A run under an evaluation budget can continue further and return another result. Memory grows with the number of
  distinct designs. The default keeps the present behavior.
- Population methods: `DifferentialEvolutionOptions`, `GeneticAlgorithmOptions`, `ParticleSwarmOptions` (through `PopulationOptions`),
  and `CovarianceMatrixAdaptationOptions` accept `skip_infeasible_objectives` (default False). Before, every batch called the objective and then
  the constraints of every row. With the option on, a batch calls the constraints first and the objective only at the rows with zero excess.
  `ObjectiveEvaluator.constraints_then_feasible_values` gives the merits, the constraint values, and the mask of evaluated rows.
  Reason: feasible-first selection reads the objective of an infeasible design only to break an exact excess tie.
  On a four-variable problem with a small feasible disk (20 members, 80 generations), the objective rows fell from 1620 to 731
  (particle swarm), from 1620 to 670 (differential evolution), from 376 to 60 (genetic algorithm), and from 641 to 417 (CMA-ES),
  with the same designs, values, and statuses. Changed signals with the option on: a skipped row has the objective value positive infinity
  (unavailable), so the best objective and `initial_objective_value` are positive infinity while their design is infeasible;
  two infeasible designs with equal excess no longer compare objectives; `counts.objective` counts only the evaluated rows; and the
  callback order becomes constraints first. The genetic NO_FINITE_CANDIDATE test reads only the evaluated rows, so a population without a
  feasible member continues and ranks by excess, and an infeasible incumbent keeps the stop reason of the loop.
  The option requires `constraint_selection="feasible-first"`, the default criterion, `population_objective_range`, or
  `best_objective_change`, and the default genetic fitness; other combinations raise `ValueError`. With the option on,
  `population_objective_range` reads only evaluated rows, and the range of fewer than two rows is unavailable, so a one-member
  population does not meet it and runs until another stop reason. Under a finite evaluation budget,
  the final check can need a new constraint query. Contract: a row-independent objective callback. In the mapped workflows the
  option adds model rows; keep it off there. The default keeps the present behavior.
- `bayesian_optimization`: the direct acquisition constraints (default `use_surrogate_constraints=False`) evaluate only the residual group
  that each SciPy constraint dictionary requests, through `OptimizationProblem.evaluate_constraint_group`. Before, each dictionary
  evaluated every constraint source and kept one group, so with separate inequality and equality callbacks each callback ran twice per
  SLSQP point. Result-signal change: `counts.constraints` and `constraint_batches` drop, so a run under a finite evaluation budget can
  continue further and return another design or status, and a stateful constraint callback sees fewer calls. The residual values are
  the same. A combined callback still runs once per group request. In a two-variable run with both groups (6 initial designs,
  6 iterations, 30 trial starts), the constraint rows fell from 4952 to 2488 and the run time from 1.60 s to 0.82 s, with the same design.
- `GaussianProcess.predict` of `bayesian_optimization` computes the latent variance in the whitened form `s2 - ||L^-1 k||**2`
  with one forward triangular solve. Before, it used `s2 - k' K^-1 k` with a full Cholesky solve (a forward and a backward solve).
  The analytic acquisition gradient uses the same variance and one backward solve for `K^-1 k`.
  Result-signal change: the deviations change in the last digits (relative change at most 2.4e-11 at 200 training rows), and the
  means do not change. Acquisition scores and SLSQP paths can differ in low-order digits, so seeded runs can differ.
  Reason: the variance needs only the forward solve. With 200 training rows the variance solve took 43 instead of 136 microseconds
  for one query and 665 instead of 984 microseconds for 400 queries.
- `optimize_performance_score` applies the solver-name rule of `solve` (case and underscores do not matter) before it decides to omit
  the constant rejection inequality. Before, only the exact spelling `"scipy-minimize"` took the omission path, so `"scipy_minimize"`
  or `"SciPy-Minimize"` ran the same SLSQP adapter but kept the constant column, whose finite differences cost model rows at every iterate.
  Result-signal change: runs with another spelling of the default solver now get the same problem as the exact spelling, so their
  evaluation counts and possibly their returned designs change. The exact spelling is unchanged, and the final qualification still
  reports a rejected returned design.
- `solve` accepts `reuse_history_residuals` (default True). With `return_best_feasible=True`, the best-feasible selection reuses the
  constraint residuals that the `GradientIteration.evaluation` records of steepest descent, conjugate gradient, quasi-Newton,
  modified Newton, L-BFGS, and trust region hold for the same design, and the final design reuses the residuals of the last record
  when it equals that record point. Before, the selection evaluated the constraints again for the start, every retained record,
  and the final design (H + 2 rows per nonlinear callback for H records). Now only the other candidates, at least the start, enter
  the batch; stored residuals count only when their columns and tolerances match the problem constraints.
  Result-signal change: `counts.constraints` and the budget use fall, and a stateful constraint callback sees fewer calls.
  Under a tight budget, a later final check can run where it was denied before, so `feasible` and the status can change.
  For deterministic callbacks the feasibility mask, the selected design, and the status stay the same. In a two-variable
  steepest-descent run with 9 retained records, the constraint rows of the workflow fell from 170 to 160. The reuse assumes a
  deterministic constraint model; `reuse_history_residuals=False` restores the full evaluation. Records of other solvers hold no
  residuals and keep the batch evaluation.
- **Breaking:** the keyword `equality_penalty_factor` of `nonlinear_constraint_violation` is renamed to `equality_residual_weight`.
  The measure `sum(max(c, 0)) + w * sum(h**2)` and its domain (finite and nonnegative; zero gives the inequality-only measure) do not change.
  No alias keeps the old name. Reason: the recovery option below uses the same name for the same weight.
  Fix: a zero weight now ignores every finite equality, also one whose square overflows. Before, `0 * inf` gave NaN for such a design.
- `FeasibleStartOptions` has the new option `equality_residual_weight` (default 1.0, the old fixed weight), finite and positive.
  It multiplies the squared nonlinear equality residuals in the recovery objective `sum(max(c, 0)) + w * sum(h**2)`.
  Before, the recovery always used the weight 1. The weight changes only the start preparation, not the constraints of the main solver.
  For the incompatible pair `2 - x <= 0` and `x - 1 = 0`, the recovered start is `1 + 1 / (2 w)`: 1.5 for `w = 1` and 1.25 for `w = 2`.
  The retained `feasibility_result` and the Pareto field `constraint_violation_feasible` use the same weight. Zero is rejected,
  because recovery could then stop at an equality-violating design whose measure is zero.
- `optimize_quantities_of_interest` and `optimize_quantities_of_interest_pareto` have the new keyword `combined` (default None):
  a constraint mapper `combined(performance, physical) -> (inequality, equality)` that returns both residual groups in one call
  per batch of usable rows. Before, the constraint groups needed two separate mappers, so a model output that both groups use was
  computed twice. Each group follows the rules of its separate mapper (raw `-inf` provenance for the inequality group, finite
  equalities, fixed widths); `None` or an empty vector is an absent group, and one zero-row call learns both widths.
  `combined` together with `inequality` or `equality` raises `ValueError` before any model call.
- Result-signal change: `ObjectiveLogger` and `ConstraintLogger` count a call and its rows before they invoke the callback.
  Before, a failed callback call was not counted. Now it counts, as the accounting boundary counts it. A call that raises
  `EvaluationBudgetExceededError` is not counted, because the budget denied it before any model work; history keeps successful
  calls only. `ObjectiveLog` and `ConstraintLog` have the new field `number_of_calls` (attempted, permitted calls, including calls
  dropped from retained history), and `number_of_evaluations` now counts the rows of these calls. A refinement log sums the call
  counts of both phases. Completed `solve` runs report the same counts as before, because a failed call ends the run with its error.
- `ObjectiveEvaluation` has the new fields `inequality_penalty_terms`, `equality_penalty_terms`, and `barrier_terms`: the policy value
  of each residual before scaling by `penalty_constant`, with zero for unused entries. Before, a record kept only the three totals,
  which stay the sums that enter the merit. The new record `ObjectiveEvaluationBatch` and the method `ObjectiveEvaluator.evaluate_batch`
  return the decomposition of a batch as arrays with one row per design; `batch.record(i)` equals record `i` of `evaluate`.
  `evaluate_batch` makes the callback calls and counts of `evaluate`. A zero-row batch keeps the widths of the callback outputs.
  Values, counts, and statuses of every solver do not change.
- `DifferentialEvolutionOptions`, `ParticleSwarmOptions`, and `GeneticAlgorithmOptions` have the new option `objective_threshold`
  (default `-inf`, disabled; inherited from `PopulationOptions`; NaN raises `ValueError`). The run stops with the status
  `OBJECTIVE_THRESHOLD` when the best member is feasible (zero tolerance-adjusted excess, also under `"scalar-merit"`) and its finite
  merit is at most the threshold. The test runs after the initial population, unless the box is fixed, and after each completed
  generation, after `stop_callback` and before the convergence test. `success` is True for `OBJECTIVE_THRESHOLD` when the final check
  confirms feasibility; a noisy constraint callback that fails the check gives `feasible` and `success` False and keeps the status.
  Before, these methods had no objective target, and `CONVERGED` was their only success. `+inf` accepts the first feasible best
  member, so a run without constraints stops after the initial population. The default keeps every run unchanged.
- Result signal: new field; no existing value changes. `OptimizationResult.constraint_violation` and
  `MultiobjectiveOptimizationResult.constraint_violation` (default None) report the largest raw excess, with tolerance zero, at the
  returned design: positive inequality and absolute equality residuals of the linear and nonlinear sources, the bound excess, and the
  integer distance. The accounting boundary sets it from the evidence of the feasibility verdict (selected row, witness, verified
  observations, or the fresh query) and adds no callback row; it is None when `feasible` is None. A design outside the bounds gets
  no nonlinear query, so its value is a lower bound. `pareto_search` reports the largest value over the returned archive rows.
  Before, a caller had to evaluate the constraints again to measure how far the returned design lies from the boundary.
  The coefficient-program and least-squares solvers keep None.
- `solve` has the new workflow option `return_constraint_tolerance` (default None, the tolerances of the constraint sources).
  A value `t` judges every returned design of the workflow with `c <= t` and `|h| <= t` for every residual column: the final
  verdict, the best-feasible candidates, and both phase verdicts of a refinement; bounds and integer coordinates stay exact.
  Before, each check used the source tolerances, so a refinement that ended slightly outside a constraint, but within the solver
  tolerance, could replace an exactly feasible search design. `t` must not exceed the smallest source tolerance, so a converged
  status can only change to `INFEASIBLE` and status and `feasible` stay consistent. A value selects the policy path, whose final
  check of each judged design costs one counted constraint query unless a selected row, a witness, or a matching observation decides.
  It applies to scalar solvers only; a Pareto solver and a custom callable raise `ValueError`.
- `solve` has the new workflow options `constraint_backoff` (default 0.0, no tightening) and `backoff_tolerance` (default None),
  and the new function `backed_off_bounds(lower, upper, backoff)`. With `constraint_backoff=d > 0`, the solver solves a tightened
  problem: inequalities `c(x) + d <= 0` and `A x <= b - d`, bounds moved inward by `min(d, 1/2) * (ub - lb)` (two finite bounds)
  or `d` (one finite bound), the start clipped into them, and the tolerance `backoff_tolerance` or `s_min / 10`. With `refinement`,
  only the refinement phase is tightened. The returned design is judged with one counted query of the original constraints, so
  `feasible` keeps its meaning; under a finite budget, a returned tightened refinement design keeps that verdict, so the workflow
  does not query the same design twice. A retained tightened phase keeps every back-off of its chain, also inside a custom solver
  that calls `solve` with its own back-off. Before, only the UAV lesson tightened its constraints, with a local recipe. Reason: a design that
  meets the tightened problem keeps the margin `s - s_min / 10` to each original requirement. Tradeoff: the design can cost more than
  a design on the original boundary, and the original-constraint check of each tightened phase can cost one more counted query.
- Result signal: the accounting boundary applies its finite-budget witness rules only when `evaluation_budget` has a numeric `total`.
  Before, `EvaluationBudget()` (a total of None, which is unlimited) also let the final feasibility check reuse `final_constraints`,
  matching observations, or the verdict of a tightened refinement phase. Now such a run makes the final counted constraint query,
  as a run without a budget does, so it can report one more constraint row per nonlinear callback. The boundary also keeps no
  callback evidence under an unlimited budget. Runs with a numeric total and runs without a budget do not change.
- Result signal: `covariance_matrix_adaptation` on a fixed box (every coordinate fixed) uses the fixed-domain status rule of
  `differential_evolution`, `particle_swarm`, and `genetic_algorithm`. When the only design has no finite merit, for example
  because a barrier of `options.evaluation` rejects it under `"scalar-merit"`, the run stops with `NO_FINITE_CANDIDATE` and
  `success=False`. Before, it reported `CONVERGED` with `success=True` and an infinite `objective_value`. A design with a finite
  merit, or with an objective that `skip_infeasible_objectives` skipped, keeps `CONVERGED`.
- Plots: `plot_point_optimization_results` with `gradient_policy="retained"` draws a saved gradient whose entries are tiny but
  nonzero, for example 1e-170. Before, the squared norm of such entries underflowed to zero, so the record was skipped as a zero
  gradient. The arrow direction now divides by the largest entry before the norm, so it is exact for every finite nonzero
  gradient, and the arrow key uses the same nonzero test. Figures only; no result signal changes.
