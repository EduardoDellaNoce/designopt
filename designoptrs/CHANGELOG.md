# Changelog

This file covers every DesignOptRs product: the Rust crates, the `designoptrs` Python package, the Julia wrapper, and the C++ interface.

## Unreleased

- Gallery sliders open paused on the first written frame. Use the new buttons to step backward or forward.

- Package checks link one representative unpublished lesson per configuration. Use `--exhaustive` to link them all.
- Package checks now compile the extracted archives of publishable crates without path dependencies.

## 0.2.0 - 2026-12-31

- Added `designopt-mdo` for coupled analysis and four monolithic formulations in Rust.
- Implicit disciplines support local equation solves and full state derivatives. Native monolithic records now use format 2.
- Added twelve distributed variants with separate local and system solver settings, work limits and numerical archives.
- Native subproblem drivers can verify stationary numerical stops or retry with a derivative-free solver.
- Both penalty methods can give each discipline a bounded local copy of its incoming targets.
- The Sellar lesson compares architecture decisions, feasibility and work with two requirement assignments.
- The feedback lesson saves native runs and plots agreement and feasible cost against discipline work.
- The cooled conductor lesson uses a tight feedback tolerance to compare units and derivative sources.

- The Rust example guide now starts with language and task choices. The algorithm tiers have their own index.
- Python, Julia and C++ have runnable lessons with independent checks. Python also covers tables, archives, plots and Box X-Ray.

- Differential evolution stage plots identify the donor and the source of each displayed trial coordinate.
- Population stage plots explain highlighted links. Each panel now returns `stack_notes` for multiple groups instead of one `stack_note`.
- The population search example separates the paths and marks their starts, directions and final designs.
- Box metrics show crowded phase endings in iteration order.
- Truss figures distinguish pinned and roller supports with hatched ground.
- Added `show_node_numbers` to truss plots. The twelve-bar example uses it to trace joints across the three panels.
- Spatial truss figures keep the projected axes and labels visible.
- A failed stationarity linear program can retry with tighter tolerances using the same model evaluations.
- Trust-region sequential quadratic programming fits three-point differences within finite bounds. A separate final check can cost extra evaluations.
- `interior-point` and `trust-region-sqp` recheck bound multipliers when rounding obscures stationarity.
- Filter sequential quadratic programming removes a redundant bound that could stop equality restoration.

- Quadratic interior-point and splitting solvers retain the stationarity residual when large curvature terms cancel. An unresolved gap cannot certify an optimum.
- Renamed the Nelder–Mead option `defer_constraints` to `defer_constraint_witness` and exposed it through the language interfaces.
- The language interfaces now accept the Nelder–Mead option `rank_check_interval`.
- The language interfaces now expose pattern search poll reuse and the number of reused values.
- Replaced `solve_linear_program` with `simplex` and `solve_linear_interior_point`.
- The Python source distribution now includes the full Cargo workspace for locked offline builds with cached dependencies.
- Corrected the Python annotations for the `line-search` selector and the `run_builtin` request from a component trimmer.

- The point dashboard now includes individual and normalized histories and pairwise projections by default.
- Added `design_matrix_svg` with both orientations of each variable pair and iteration histories on the diagonal.
- Optimization lessons now show the solver in `main` and explain individual steps separately.
- Lessons with replay now save sliders and GIFs by default. Use `--no-gif` to skip GIFs or `--static` for stills.

- Added integer and conic programming lessons that check bounds and certificates.

- Added Pareto and expensive optimization lessons that compare predictions with measured outcomes.

- Added global search and population lessons with recorded selection and sampling decisions.

- Added derivative-free, stochastic and proximal lessons with recorded step checks.

- Added worked lessons for mathematical programs and nonlinear constraints.

- Added least-squares, equation and feasible direction lessons with independent checks.

- Added full direct search and step control lessons with trial order and result views.

- Added a four-lesson gradient course and five line-search lessons with full solver runs.

- Fixed missing trials and clipped curves on logarithmic axes in line-search progress plots.

- Added illustrated Rust examples for StoGO box selection and ESCH mutation.

- Added `stogo` for smooth box objectives. Sampled gradients rank boxes without certifying a global minimum.
- Added `esch` with bounded Cauchy mutation and integer coordinates to population search.

- Added six illustrated Rust examples for simplex warm starts, integer search, cuts, bounds and cone geometry.

- Recheck affine constraints from their coefficients when cancellation can hide a violation in `solve`.

- Added integer variable indices to linear programs. Continuous solvers require an explicit relaxation.
- Added simplex warm starts with dual pivots after bound changes.
- Added branch-and-bound for mixed-integer linear programs.
- Added optional Gomory cuts for mixed-integer linear programs.
- Added nonlinear branch-and-bound with conditional convexity bounds.
- Added outer approximation with a mixed-integer linear master.
- Added interval arithmetic and Hessian eigenvalue bounds.
- Added spatial branch-and-bound with separate rigorous and estimated bounds.
- Added conic programs with nonnegative, second-order and positive semidefinite blocks.
- Added an interior-point conic solver with checked bounds and infeasibility certificates.

- Added six examples of grid refinement, model-based trial selection and Hyperband promotions.
- Preserved small expected improvements when a large prediction uncertainty offsets a tiny tail probability.
- Reported numerical failure when every sampled hypervolume gain rounds to zero despite a positive total.
- Added `MultiFidelityProblem` with separate limits on rows and cumulative resource charges.
- Added `simplicial_homology_global_optimization` with grid refinement and local Nelder-Mead searches.
- Added `radial_basis_optimization` with global and local trials by default.
- Added `tree_parzen_estimator` with joint density kernels by default.
- Added `random_forest_optimization` with a uniform draw every fifth iteration by default.
- Added `successive_halving` with all Hyperband brackets by default.
- Added `multiobjective_bayesian_optimization` with ParEGO by default and optional expected hypervolume improvement.
- Added `pool_size_stable` for a stable count of candidate minima without a convergence claim.

- Added eight runnable figures for constrained solvers and convex programs.
- Added progress callbacks for interior-point linear programs and all quadratic program methods in the language interfaces.
- Added `interior-point` for smooth constraints with positive slack variables.
- Added `trust-region-sqp` for normal and tangential steps inside a shared radius.
- Added `filter-sqp` for trial acceptance by objective and constraint violation.
- Added `reduced-hessian-sqp` with dense working bases and elastic subproblems.
- Added `generalized-reduced-gradient` with Newton feasibility restoration.
- Added `cobyqa` for quadratic models of nonlinear constraints without derivatives.
- Added the interior-point method for linear and convex quadratic programs. Simplex and active set remain the defaults.
- Added ADMM for convex quadratic programs with polishing enabled by default.
- Added `dual_infeasible` for a verified improving direction without a verified feasible point.
- Added the Hock–Schittkowski reference cases 71, 72, 76, 100 and 106.

- Added runnable figures that explain interpolation, retained curvature and constrained steps in five derivative-free solvers.
- Added `cobyla` for constrained search with linear interpolation.
- Added `uobyqa` for unconstrained search with a full quadratic model.
- Added `newuoa` for unconstrained search with minimum-change curvature updates.
- Added `bobyqa` for quadratic interpolation inside a finite box.
- Added `lincoa` and `NonlinearConstraints::from_linear` for search with explicit affine constraints.
- Fixed Moré–Sorensen steps when nearby eigenvalues mask a solution at the singular shift.
- Added runnable figures for global search, population updates, Pareto selection and scalarization. Each example explains one solver decision.
- Scalarized Pareto runs count interrupted transformed callbacks and flag incomplete local work.
- Pareto search results now report whether an iteration or evaluation limit stopped the search.
- Added shared row accounting for nested local runs and `PointSolver::is_local`.
- Added `dividing_rectangles` with DIRECT by default, optional DIRECT-L and an optional Lipschitz gap certificate.
- Added `simulated_annealing` with Gaussian visits and geometric cooling by default. Local search is optional.
- Added `basin_hopping` with limited-memory BFGS by default and separate local results.
- Added `multistart` with all starts by default and optional single-linkage and scatter-search filters.
- Added `controlled_random_search` with simplex reflection and local mutation.
- Added `stochastic_ranking_evolution_strategy` with the improved variant by default.
- Added `natural_evolution_strategy` with full covariance by default and a separable option.
- Added `artificial_bee_colony` with feasible-first selection by default.
- Added `ant_colony` for continuous variables with rotated kernels by default.
- Added adaptive geometry survival and its scores to `pareto_search`. Crowding remains the default.
- Added `strength_pareto_evolution` with a fixed mating archive.
- Added `hypervolume_evolution` with exact contributions by default.
- Added `decomposition_evolution` with Tchebycheff scalarization and crossover by default.
- Added `scalarized_pareto_front` with augmented Chebyshev subproblems by default, objective limits and achievement scalarization.
- Added normal boundary intersection with archive dominance checks.
- Added goal attainment, per-goal checks and smooth minimax transformations.

- Extended `OPTIMAL` to verified global gap certificates within tolerance.
- Extended `EVALUATIONS_COMPLETED` to fixed schedules that finish before a budget limit.
- Added examples that compare reflection, a rectangular dogleg and refitting after a coefficient reaches a bound.
- Added examples of derivative-free searches, momentum restarts, batch losses and evidence for equation solvers.
- Added examples of negative curvature, spectral acceptance, Lanczos subspaces and constrained search directions and models.
- Added square equation problems. A stationary non-root now reports `residual_stationary` with `success=false`.
- Added composite objectives and proximal operators for absolute values, boxes, nonnegative coordinates and Euclidean balls. Validated domain exclusions survive nested evaluators.
- Added finite-sample objectives that count each loss and gradient sample against the row budget.
- Added truncated Newton steps with projected line search and Hessian-vector products.
- Added the dense Moré–Sorensen trust-region solver with a check of the final step over the ball.
- Added the generalized Lanczos trust-region solver with a separate convergence check in the reduced space.
- Added spectral projected gradients with a nonmonotone line search.
- Added proximal gradient steps with optional acceleration and adaptive restarts.
- Added stochastic gradient updates with learning-rate schedules and a final full-gradient check.
- Added feasible directions for inequalities with a feasible start.
- Added gradient projection with active-set restoration and multiplier checks.
- Added quadratic models to conservative moving asymptotes. Reciprocal models remain the default.
- Added Powell direction sets and signed Brent line minimization.
- Added mesh adaptive polls and a progressive barrier to pattern search. Coordinate polling remains the default.
- Added Subplex for simplex searches in adaptive subspaces.
- Added implicit filtering for objectives with small-scale noise.
- Added reflective trust-region steps for bounded nonlinear least squares.
- Added Dogbox for nonlinear least squares with rectangular trust regions.
- Added nonnegative and bounded linear least squares.
- Added Powell hybrid steps for square equations.
- Added direct and inverse Broyden updates for square equations.
- Constrained methods now count completed objective gradients even when the Jacobian budget runs out.
- Constrained stationarity tests now withhold success when the descent rate or threshold overflows.

- Differential evolution plots show the recorded mutation strategy, donor sources and adaptive controls for jDE and SaDE.
- Added the `cma_covariance` lesson. Compare the sampling ellipses of full and diagonal covariance adaptation.
- Added the `cma_restarts` lesson. Compare how increasing and bi-population restarts spend the evaluation budget.
- Added the `mixed_integer_operators` lesson. Follow two children through Laplace crossover, power mutation and randomized truncation.
- Added the `pareto_survival` lesson. Compare survival by crowding, reference directions and aspiration points.
- Added the `trust_region_dogleg` lesson. Follow the path from the Cauchy point toward the Newton point until it meets the trust boundary.
- Added the `trust_region_sr1` lesson. See how a rejected step changes a symmetric rank-one model.
- Added the `robust_fit` lesson. Compare how a shifted observation affects least squares and a Huber fit.
- Added the `quasi_newton_updates` lesson. Compare the contours and steps predicted by two inverse Hessian updates.
- Added the `conjugate_gradient_restarts` lesson. See why Powell’s test discards the previous direction.
- Added the `conservative_mma` lesson. Follow the retry when a moving-asymptote model underestimates a trial value.
- `multiobjective` generates reference directions, normalizes objectives and measures individual hypervolume contributions.
- Quasi-Newton search supports the Davidon–Fletcher–Powell (DFP) inverse update. The existing BFGS update remains the default.
- Trust-region search can learn a symmetric rank-one or BFGS model from trial gradients, including rejected trials.
- Conjugate-gradient search adds four coefficient formulas and optional Powell restarts. Coefficient callbacks now take the previous direction as a third argument.
- Trust-region search can follow a dogleg path. A failed Cholesky factorization selects the Cauchy step.
- The method of moving asymptotes can retry a step until its model bounds the measured values.
- Covariance matrix adaptation adds increasing and bi-population restarts with a summary for each run.
- Diagonal covariance adaptation stores one variance per variable for separable problems.
- Differential evolution adds individual control parameters (jDE) and learned strategy probabilities (SaDE).
- Pareto search can preserve diversity along reference directions for many objectives.
- Pareto search can favor solutions near specified aspiration points.
- The genetic algorithm adds Laplace crossover and power mutation for mixed-integer designs.
- Gauss–Newton and Levenberg–Marquardt support robust losses and report inlier and outlier counts.
- The sampling lesson shows how cell counts change when Halton and Sobol samples double.
- `halton_sample` and `sobol_sample` generate repeatable blocks. Scrambling is off by default. Existing samplers are unchanged.
- `bunch_kaufman` factors symmetric matrices for inertia counts and solves. `trust_region_secular_equation` gives the residual and derivative.
- `hessian_vector_product` applies a Hessian without forming it. Trust region still uses a dense matrix by default. Counts now include `hessian_vector_products`.
- `wolfe_conditions_svg` shows which retained trials pass the decrease and curvature tests.
- `strong_wolfe_search` and `approximate_wolfe_search` record acceptance and gradient use. Existing solver defaults are unchanged.
- `benchmarks` adds reference minima, active sets and Pareto fronts for testing optimization methods.

- The plotting crate and Python wheel keep font credits beside the font licenses. Each `NOTICE` has three lines.
- The static checks validate local Markdown links, images and heading fragments.
- The pre-commit hook runs Ruff when the Python bindings or their configuration change.
- `xtask` prints a focused retry command after a failed check. The new `--step` option records a partial run.
- `truss_diagnostic_svg` draws compression members hollow by default, also in 3D scenes: an
  outline in the member color around a white core. `TrussPlotOptions::compression_style`
  (`CompressionStyle`: hollow, dashed, or solid; Python key `compression_style`) replaces
  `negative_linestyle`. The sign keys read "tension" and "compression". `truss_svg` also draws
  negative members hollow, and its sign keys drop the "(solid)" and "(dashed)" suffixes.
  `TrussStructureOptions::extra_legend` takes a `TrussKeySymbol` (a patterned line, a hollow
  line, or a ring), and `SceneSymbol::HollowLine` ("hollow-line") keys hollow members.
- The name of the z axis of a 3D scene reads upward along its edge, as in DesignOptPy, 6 pixels
  from its tick labels.
- 3D scenes order dense translucent surfaces faster, with the same paint order as before. A
  region of sub-pixel faces in a design-space frame, as in a three-coordinate evolution panel,
  takes about 4 s instead of 2 to 4 minutes in a release build. The paint order skips overlap
  tests and nearer-face searches that cannot change it. Two of these skips are rounding-safe
  bounds: a face of rounding size overlaps nothing, and a pair whose depths stay within the
  stroke reach over their whole possible overlap gets no order.
- A projection with the legend beside the plot places its plot at the top, under the title,
  when the legend column is taller than the plot. Before, the plot was centered on the legend.
- SVG, PNG, and GIF files save on Windows when their path has more than 260 characters.
  Before, the save failed with "failed to persist temporary file", for example at the last
  figure of `tutorial_07_batch_analysis` below a long `--output` folder. The new
  `designopt_core::extended_length_path` gives the Windows extended-length form of a path.
- A single lowercase Greek letter in a math span, such as `$α$` in "step size $α$", is a variable
  in TeX math italic: the markup writes its mathematical italic letter (U+1D6FC for α), and the
  bundled font `DesignOpt Math Italic`, a subset of Latin Modern Math, draws it. The text italic
  α of CMU Serif would read as the letter a. Capital Greek letters stay upright, as in TeX.
  `SvgPlot::with_embedded_font` embeds the used letters.
- `SvgPlot::with_embedded_font` puts its `<defs>` after the root `<title>`, so the accessible name
  stays the first child and `SvgPlot::with_description` also works on a figure with embedded fonts.
- The Python package exposes `surrogate_validation_svg`, the identity and residual views side by
  side with one statistics note, and `SvgPlot.with_description`, which adds an accessible name and
  description to a figure.
- `PointResultPlotOptions::show_surface` is an `Option<bool>`. `None`, the new default, draws
  the objective surface in a full-width figure only, as in DesignOptPy: in one column the surface
  box is small, and the contour panel shows the same landscape. `Some(true)` keeps the surface.
- `objective_progress_svg` counts every drawn population of the static view against
  `figure.max_points`. Before, it counted only the largest population.
- Every population stage view is `figure.width` wide (640 pixels at full width). A view whose
  content is higher than √2 times the width is φ (1.618) times as high, as in DesignOptPy: the
  full-width genetic-algorithm view of the example is 640 x 1036 pixels, and the
  differential-evolution view 640 x 1035 pixels (its rows change in whole pixels). Above that
  height, panels of one screen scale, such as the differential evolution panels, narrow with
  equal outer margins and keep square data areas, down to the width that their axes need; other
  panels lose height. Before, a full-width view of two or more columns was 760 pixels wide, and
  a view of one screen scale could be taller.
- A static population stage view moves a stack count ("n ... here") without a free position
  into a footnote line, `stack at (x1, x2) = (a, b): counts`. A count that shares its label
  with a ring name leaves that label when the label has no free position. Before, the count
  could cover marks or be lost (issue 156).
- A population stage panel in a low cell keeps the smallest data width of a canvas (80 pixels).
  A figure is rejected as too narrow only after its left margin is measured. Before, two-variable
  genetic-algorithm and differential-evolution views in the `GoldenLandscape` and
  `IsoLandscape` single-column shapes failed with "figure is too narrow".
- At `FigureColumn::Single`, a stage heading wider than its grid column breaks after its colon,
  such as "2. donor vectors:" above the formula, so the view keeps the column width.
- A static single-column differential-evolution view moves the donor step name, "r1, donor:
  step (dx, dy)", into a footnote line when it has no free position, so it does not cover the
  axes.
- PNG and GIF copies have no size cap. `FigureExporter::write_png` takes `scale: Option<f64>`
  and returns the raster size; `GifOptions::scale` (and `scale` of `write_gif` and
  `RotationGifOptions` in Python) is `None` by default. The default keeps 2 (PNG) or 1 (GIF)
  raster pixels per SVG pixel when the shorter side is then 600 to 1000 pixels, and otherwise
  takes the scale that puts it at the nearer bound. An explicit scale is any finite positive
  value and is written exactly; only the limits of the renderer and the file format give an
  error. `png_fitting_scale`, the 1920-pixel width cap of the example runs, and the 16384-pixel
  and 16,777,216-pixel raster caps are removed. The example `PNG:` line gives the pixel size.
- In PNG and GIF copies, the minus, plus, and equals signs of a label with a white halo draw as
  dark as other signs. Before, they drew light gray (issue 157).
- A run name in a batch figure has at least 4.5:1 contrast on white, with the rule of
  DesignOptPy: a light run color starts from its 0.6 shade, and the channels shrink by 10 %
  steps until the contrast reaches 4.5. Periwinkle `#8888EE` writes its names in `#6363AD`,
  mauve `#BB88AA` in `#88637B`, yellow `#CCBB44` in `#7A7028`, and cyan `#66CCEE` in `#3D7A8E`.
  The marks keep their color.
- In the purity panel of the batch sensitivity figure, a stack count ("+n hidden under ...")
  keeps 4 pixels from a value label beside it. Before, the two texts could overlap.
- `nearest_shape_height` gives the standard height of a content-driven figure, as the
  `FigureShape` docs state: the nearest shape up to √2 times the width, and φ times the width for
  a higher content height. The rows then grow or shrink to fill it; a view keeps a higher figure
  only where its rows reach their smallest height. The SSO frame figures and the section plots
  follow the same rule. Before, these heights stopped at √2 times the width (rows smaller than
  their content) or took the 2:1 portrait height. The evolution grid `Component0/Iterations` of
  `tutorial_09_component_solution_space` is 640 x 1036 pixels (was 640 x 905).
- A cross-validation figure higher than √2 times its width is φ times as high: the data areas of
  every grid row grow by an equal share, or shrink when the figure is at most 5 % higher. Such a
  data area shows a wider range on its longer side, so both axes keep one screen scale. A figure
  more than 5 % higher than φ times its width keeps its content height: for example, a one-fold
  figure with residual panels and 360 x 200 panels stays 304 x 525 pixels. So does a figure
  whose range cannot be widened exactly in `f64`, such as a range near `f64::MAX` or among
  subnormal values. The per-fold example figures are 639 x 1034 pixels (were 639 x 1044).
- A figure of the SSO frame with a fixed height, such as an evolution grid, reaches that height
  also when its panel titles wrap in the smaller panels. Before, it could be up to one title line
  per row higher.
- A scatter-matrix data area can be 120 pixels wide (was 204), so three matrix columns fit the
  640-pixel full column width.
- A metrics title of `cross_validation_svg` that is wider than its panel breaks after R², and
  the panel grows by that line, so its data area keeps its size. Before, only rows of four or
  more panels broke it, and a narrow panel cut the title.
- A vertical-axis label of the point-result views can have a line break; its lines stack toward
  the tick labels. The scalarized-objectives view writes "final minus current, normalized" on two
  lines, as in DesignOptPy.
- The example figures are at most 640 pixels (6.4 inches) wide: more panels make a figure taller,
  not wider. This applies to the dashboards, the truss cases, the progress views, the SSO grids,
  the surrogate views, the cross-validation views, and the Pareto archive view. The `columns`
  of `ComponentEvolutionOptions` is a maximum: a series takes at most the columns of 240 pixels
  that fit the column width (two).
- Examples: each UAV component has one solution space figure of all products
  (`component-<k>-<name>/solution-spaces-all-products`) and one per product
  (`solution-spaces-product-<p>`), in place of one grid of tiles. A 3D scene fills a 640 x 640
  square and a 2D view a 640 x 453 figure, so each view has the full width.
- The objective panel of `pareto_archive_svg` writes its note on three lines: "objective space;",
  "archive: non-dominated set found,", and "not a certified Pareto front", as in DesignOptPy.
- A static population stage view moves the ring names of a role into the legend entry of that
  role when one of them has no free position, such as "competing members 1, 2" or "candidates
  1, 2 of the highlighted couple", so no name covers a mark or a link.
  It also omits the legend entry of a step or of dashed links shorter than a ring diameter,
  because the rings hide them. The donor label "r1, donor: step (…)" breaks after "donor:", so
  the step stays on one line.
- The zoom note of a population stage view is one statement, such as "each panel zoomed in x1, x2
  to the designs of its stage (not the bounds); the zoom of stages 3 and 4 does not use
  the candidates of other couples". The count of the markers outside the views comes
  first, the note "no contour line in the zoomed views: each lies inside one objective band"
  comes last, and the name leaders are dark gray. That note counts a level segment that crosses a
  view with both ends outside it, so it no longer appears when two bands show.
- The objective progress view of three or more variables (the triangle) has one key below the
  title, over all cells, in up to three aligned columns, as in DesignOptPy. The objective history
  no longer shares its cell with the key.
- The local-view note of the gradient progress view writes a norm or step length in power form
  as a power ("4.6×10⁻⁵"). Before, it showed the escaped superscript markup as text.
- The legend of `truss_structure_scene` writes a deformation scale in power form as a power and
  an `extra_legend` text with one escape. Before, it showed the escaped superscript markup and
  "&amp;" as text. A region layer with an opacity below 0.001 no longer writes malformed SVG.
- The metric captions of the cross-validation view (`cross_validation_svg`) write a metric in
  power form as a power with three significant digits ("RMSE = 1.50×10⁻⁵"), as DesignOptPy does.
  Before, they showed the escaped superscript markup as text.
- An axis whose range holds no tick step, such as [1e-310, 2e-310] or 100000 to the next
  floating-point number, labels its two ends in power form as powers ("1×10⁻³¹⁰"). This applies
  to the SSO views, `CandidateSliceData::layered_row_svg`, the component evolution panels, and
  `ProjectionData::grid_svg`. Before, those end labels showed the escaped superscript markup as
  text.
- The scalarized-objectives view gives every panel one data width; the grid column of the shared
  key is wider by the key. The final-design stack note takes one line when it fits. The
  normalized panel note reads "each objective scaled to [0, 1] over its recorded range".
- The design panel of the constrained progress view sits at the top of its cell, and the two
  history panels of two variables share one left edge.
- New `AxesOptions::legend_columns` sets the legend columns of `diagnostic_svg`; `Some(1)` gives
  each entry its own row. A grid wider than the figure falls back to the automatic layout in
  entry order. The component requirement space example uses it, as DesignOptPy does.
- Cross-validation figures with metrics define RMSE once, in a note line under the panels.
- The classifier key of the predicted accepted region has a thin gray edge, so it stays visible
  in a gray print.
- Projection figures (X-Ray exports and solution-box projections) draw the solution-box key as a
  line in the box stroke, wrap legend texts at 28 characters, and deal each class over
  interleaved drawing layers (at most 16, about 100 marks or more each), as DesignOptPy does, so
  in a crowded region each class shows about in proportion to its count.
- In the truss structure figure, a label such as "3 node markers overlap" above the drawing, with
  a dotted leader, marks optimized nodes whose markers cover each other. The vertical range grows
  until the label fits inside the plot, and near a side of the plot the label moves inward, so no
  part of it is cut.
- A pinned support triangle is light gray (`PHASE_COLOR`) with a dark gray outline, so it stays
  apart from a dark gray deformed truss. A roller support stays white inside.
- The name of a steep 3D axis, such as the z axis, keeps 6 pixels from its tick labels (was about
  19), as the name of a vertical 2D axis does.
- A deformed truss is dark gray (`NEUTRAL_COLOR`) by default in the truss structure figure and
  the truss diagram, because blue means compression in the signed response panels. A truss
  without displacements stays blue.
- New `Camera3d::z_axis_left` puts the z-axis ticks and name on the left edge of the 3D box. The
  spatial truss cases use it, as DesignOptPy does. The color key of a 3D truss diagram is at most
  0.6 of the figure height, so it stays about as long as the drawn truss.
- A projection with box shares (a dense X-Ray projection) draws the solution-box outline above
  the marks, as DesignOptPy does, and a projection with its legend beside a taller legend keeps
  the full plot size, so the legend no longer shrinks the plot.
- The solution-box projections of the data-to-model example count, per panel, the samples inside
  the box and the bad samples among them in a note.
- In 3D scenes, tick labels of two different axes keep half a text line more apart, so a corner
  label no longer stands directly under the label column of another axis.
- The SSO purity view adds a caption note when consolidation iterations share points, such as
  "consolidation: 20 iterations at 14 distinct points", because the markers of a shared point
  draw as one.
- The SSO item views (component measures, interval widths) draw an earlier item larger, around
  a later item whose center lies within 0.2 marker sizes (open markers) or 0.3 sizes (filled
  markers), in place of its normal marker. The enlarged marker contains the later marker with a
  clear gap of 1 pixel. Where its outline would come within 1 pixel of a marker of the previous
  or next iteration in the final layout (at that marker's full size, enlarged or not), the
  earlier marker is drawn on top of the later one at its normal size instead. Where the open
  marker of the item already rings its filled marker, the markers stay as they are. The markers
  after trimming lie above all markers before trimming, as in DesignOptPy. A note explains the
  enlarged marker ("enlarged marker: two components at about the same value").
- The SSO purity view (`NormalizedMeasureSample`) joins two consolidation squares less than one
  square width apart with a white band, so no piece of the path shows in the narrow gap.
- The SSO purity view draws the consolidation squares in two passes, white underlays first, so
  overlapping squares merge into one shape. The marker of each callout point lies on top with a
  white edge, so the ring shows which of two overlapping markers it names.
- The batch cost view writes "(non-dominated)" after the name of a ringed run when its ring
  encloses the marker center of a dominated run.
- The SSO purity view draws each callout on an opaque white box, so a gridline does not show
  between its glyphs.
- The non-dominated note of the batch cost view reads "no other run has at least its measure at
  no more cost and is strictly better in one".
- History panels leave room for their largest mark (a marker, the open marker around an equal
  marker, or a feasibility ring) at the lowest and highest value, so no mark is cut or touches an
  axis. Design-variable histories show at least three value ticks. The contour panel of the
  result dashboard widens its bounds margin the same way, so a start ring or a final diamond on a
  bound stays clear of the axis lines.
- Design-variable histories draw a larger open marker of an earlier variable where a later
  variable has the same value, so a shared start value keeps both markers visible. Two values are
  the same when their positions on the value axis differ by at most 1e-9 of the panel span, so a
  large offset or a log axis gives no false ring. The legend names it "same value as the marker
  inside".
- The Python plotting functions take the new controls: `legend_columns` in `axes`, `note` and the
  `"bar"` series style of `diagnostic_svg`, `z_axis_left` in `camera`, `fit_height`, `key_room`,
  and `show_node_movement` of `truss_structure_svg`, `key_room` of `truss_diagnostic_svg`, and
  `region_labels`, `class_labels`, and `notes` of the evolution legend.
- Logarithmic axes label decades at exponents that are multiples of 1, 2, or 5 times a power of
  ten, and keep at most one tick more than their bin count, as linear axes do.
- A marker key is at most one text line high (1.1 legend sizes), also when it copies a larger
  plotted mark. The keys of open start circles, final diamonds, selection rings, line-search
  trials, and scalarized recorded designs copy the plotted size and stroke width up to this limit.
- New `SvgPlot::with_description`: sets the accessible name and adds a `<desc>` that states the
  result. The surrogate examples describe their results, and the solution-box projections name
  the box and the fitted model.
- The residual panel of the surrogate regression example has the y label "residual (N)".
- Legend keys show the plotted mark: the training points of the model sections, the marks of the
  population progress pair panels, box and bounds outlines (their stroke width), the casing of a
  light line, and the filled square of the trim-grow-trim view.
- The lines of a wrapped legend entry are one legend size apart; entries are 1.3 apart. A group
  header in a legend has half a line more space above it.
- In-plot scale notes of the gradient and constraint progress views use the note size.
- The constraint progress view marks the start with a smaller feasibility marker inside the start
  ring, so the cross of an infeasible start stays apart from the ring.
- The cross-validation fold titles stand 8 pixels above their plot.
- The surrogate regression example uses the full-column text sizes.
- The steepest-descent example minimizes the elongated quadratic `(x1 - 1)^2 + 2 (x2 + 2)^2`, so
  its objective history shows linear convergence over several iterations.
- New `TrussStructureOptions::show_node_movement`: a dark gray line, with a white casing in 2D,
  joins each moved node of the initial truss to its optimized position and stops at the node
  markers at its ends, so no marker is cut. The movable-node example draws it in the comparison
  figures, keyed "node movement".
- `truss_svg` fills its legend by rows of two, so each pair (undeformed and deformed, support and
  load, tension and compression) shares a row, as in the planar truss figures.
- The spatial truss cases use the camera azimuth -75 degrees (was -60), so the two compressed
  bars of the twelve-bar truss no longer share one projected path.
- The trim, grow, and trim-again figure of the candidate-region example outlines the region of the
  previous stage (dashed, "previous stage"), so the growth step is visible.
- An X-Ray projection whose title reaches over the legend column starts its legend one row
  lower, so the title does not read as the legend heading.
- The batch sensitivity view counts the runs hidden under each marker that fully covers other
  runs. A run is hidden when its marker lies inside the outline of the marker above it, as
  DesignOptPy does. The count stands below left of its marker. It names the reference run
  ("+3 hidden under S001"), gives the range of hidden values that read differently from the
  covering value ("+4 hidden: 0.848 to 0.920"), and states how many hidden runs have the other
  fill ("+1 hidden (1 filled)"). The "+" has the weight of the digits.
- The batch cost views draw a white halo around each run marker, so two runs at almost one point
  stay two marks.
- Batch final-value labels start past the reference line instead of on it.
- SSO figure notes stay on one line when they fit 90 % of the figure width (at most the width less
  16 pixels). Longer notes wrap within 85 % of the figure width, break after a clause ("; ", then
  ", "), never after a short function word such as "at", and take the narrowest width with the
  same line count.
- Equal-scale diagnostic axes share the finer automatic tick step of the two axes, as the
  DesignOptPy geometry lessons do.
- SSO callouts are placed twice, the second time against all other callouts, so two leaders do
  not cross where a free place exists. A leader does not leave its ring through a marker centered
  outside the ring, and a callout avoids text on a horizontal grid line. A callout also tries four
  shallow directions beside its point. A callout of a point that several iterations share names
  them all, such as "last, k = 35 to 40".
- The size-purity path grays run exactly from light to dark, and its key shows both grays, as in
  DesignOptPy.
- The iteration axis of the SSO metric views leaves room for the last-iteration ring and the
  returned-box diamond.
- ComponentMeasures: line-end names at the legend size; keys "before trimming (open markers)"
  and "after trimming (filled markers)".
- ComponentMeasures and IntervalSizeNormalized end the axis at the nice tick at or above the
  largest value (was 1.1 times the largest value), or just above a largest value on a tick.
- TotalTimeElapsed writes its long row names on two lines, names the unattributed rows "time not
  attributed to a stage" and "n minor stages and time not attributed", and breaks its panel note
  after the comma.
- An equal-scale `diagnostic_svg` plot that is narrower than the figure stands under the
  centered title, as far as the axis margins allow.
- The two-ellipse box lesson figure is 35 pixels taller, so its plot keeps two thirds of the
  width above the three-line note.
- The timing views report time not attributed to a stage once it exceeds a millionth of the run
  time (was 0.1 %), so the stage shares add up to the run time.
- New `SeriesStyle::Bar` of `diagnostic_svg`: a 4-point bar in the exact series color. The
  component requirement-space example draws its interval bars with it, in the component color.
- PNG and GIF exports draw minus, plus, and equals signs with the weight of the digits. The CMU
  Serif rule (0.023 em) drew as a gray hairline. SVG files are unchanged.
- The nabla sign "∇" stays the character U+2207 in figure text (it was a rotated "Δ"). Figures
  that use it embed a one-glyph font for it.
- The constraint progress view marks an infeasible design with a filled cross with a dark edge,
  as DesignOptPy does.
- `point_optimization_results_svg` gives a contour or surface row 1.6 times the height of a
  history row, as DesignOptPy does. The start ring of a design path at a domain corner is not
  clipped.
- The Bayesian progress views center the title and the legend over the axes, as DesignOptPy
  does. The key draws the new design as the tinted diamond of the panel. Interval labels write
  "±1.96 σ" and "±1 standard deviation".
- `cross_validation_svg` panels reserve no count-note line of their own; the figure writes one
  note under all panels. The data areas then fill their panels. `panel_width` accepts panels from
  180 pixels (was 240). The cross-validation example is 9.9 in wide (was 11.9 in), with the 1 in
  data areas of the DesignOptPy figure.
- Markers outside a zoomed stage or population view are edge triangles in their marker color
  (filled or open), not gray.
- Stage legend entries wrap inside a single-width figure. At the single width, the four stages
  form a 2 × 2 grid with compact panel margins, as in DesignOptPy, not a 19-inch column. Each
  stage heading keeps one line of space from the axis label above it. A stack count at a named
  ring is the second line of that name.
- The static 3D objective progress view draws the earlier populations in light gray, and its key
  names them and the design bounds.
- `contour_overlay_svg` takes a `key_title` argument: a muted line above the legend that says
  what a series marker is. Its line-and-marker series nest: an earlier series has larger markers.
  The lesson search-path figure uses both, draws the analytical minima as plus signs above the
  paths, and gives the shape cycle only to series without an explicit shape.
- The final stack-count note of a projection panel also avoids the recorded-order line.
- Examples: the constraint-progress views take 9.6 × 6.8 inches and the line-search view 6.4 ×
  3.96 inches, as in DesignOptPy. The gradient-progress design panel has seven tick intervals.
- The objective progress view of a population method names its markers "best design of an
  iteration". The lesson path figures are titled "Best-design paths on objective contours".
- The line-search view has five tick intervals on a linear step axis, and constraint design
  panels under equal scaling have seven, as in DesignOptPy.
- A violation panel without a positive violation labels only zero and the tolerance. Symmetric
  logarithmic axes have no minor ticks, as in Matplotlib, and a symmetric-logarithmic violation
  axis labels every decade, as in DesignOptPy.
- The gradient-progress local-view label has an opaque chip, and the local panel draws its axis
  lines above the contour bands. The scalarized stack-count note has an opaque chip inside the
  data area.
- `contour_overlay_svg` has at most five tick intervals per axis, as the DesignOptPy contour
  view, so the lesson search paths label every second integer on [-4, 4].
- Objective backgrounds fill the bands of the piecewise-linear interpolant of the grid values, so
  band edges are smooth lines, not cell steps.
- `scalarized_objectives_svg` draws the scalar-objective history, with the shared color key, in
  the free cell of the projection rows. The final stack note sits near its design, off the grid lines, with a
  muted leader.
- The line-search view on a linear step axis leaves 8 % of the objective range below the curve and
  5 % above it, so the accepted-trial ring clears the axis.
- The objective progress key of a population method reads "best-design color: light early, dark
  late": the population points are gray, not colored by iteration.
- Stage figures place the ring names and the stack count of a panel in one step. A label takes
  the nearest position whose text covers no marker, ring, highlighted link, arrow, other label,
  or axes edge, and whose leader crosses no marker, ring, label, or leader. The most constrained
  label chooses first. A wide stack count breaks after its comma. A faded filled marker keeps its
  edge at full opacity, so faded donor stars stay visible.
- The objective progress key of a 3D population view takes two aligned columns.
- An equal-aspect panel too small for a common tick step with room between its labels gives
  the vertical axis the horizontal step, so both axes keep one step.
- The X-Ray bundle export draws each projection at the full-width ISO landscape size (640 × 453
  pixels, was 900 × 600), with the panel title at the axes-title size, so its text has the size
  of the DesignOptPy export.
- `projection_svg` shrinks dense markers to at least 0.45 of their area, as
  DesignOptPy does, and its legend keys keep the undensified area. Layer counts in the legend use
  a thousands separator ("1,188"). Notes of `projection_svg` and `grid_svg` wrap into lines of
  balanced width, and a one-letter word or "the" stays with the next word.
- `grid_svg` keeps the last x tick label of a row inside the figure. `figure.height` is now the
  largest height: a grid of squares that fill the width is as low as its drawing, without empty
  bands above or below the panels.
- 3D scene titles (`scene3d_svg`, also the panels of the spatial truss figures) are centered over
  the scene, not over the scene and its color key.
- The truss figures scale bar widths and node markers with the width class, so a
  single-column figure has thinner lines.
- The undeformed reference of `truss_svg` and `truss_diagnostic_svg` is 0.75 of the member width
  (was 1.6 pixels), as in the planar truss figures. Truss node markers have a radius of 3.5
  pixels on the result and 2.5 on the reference (were 2.8 and 2.0), as in DesignOptPy.
- New `TrussStructureOptions::key_room` and `TrussPlotOptions::key_room`: a truss panel keeps
  the room of the widest of these color keys without drawing them, so the deformation, strain,
  and stress scenes of one figure take one offset in their cells.
- At a 3D box corner, a tick label of a flat axis moves out of the way of the label column of a
  steep axis, so the z labels stay aligned beside their ticks.
- New `EvolutionLegend::class_labels`: replaces the legend text of chosen sample classes. The
  evolution renderers reject a region label, class label, or note with a character that XML
  forbids, as they reject such a title.
- `projection_svg` draws the solution box in two layers: the full outline below the samples and a
  0.6-point centerline above them. The box edge stays continuous and hides no sample. The white
  under-stroke of the box and the interval guides is gone. The Box X-Ray projections use the same
  outline.
- `projection_svg` notes keep a variable with its range and a class with its share on one line.
  A square panel with engineering ticks has the same tick count on both axes.
- The Box X-Ray export note calls the key the legend, as the figure does, and states the overlap
  of dense marks before the marker rule.
- Examples: the candidate-region growth figure counts, per panel, the rejected samples inside the
  drawn region that component 2 excludes (open triangles) and those that every component region
  holds (filled squares). A corner-removal region draws its exact outline, with right-angled
  corners. The data-to-model solution-box projections put their sample note under the figure,
  fit the figure height, and name the keys "solution box", "box bounds", and "outside the design
  space".
- Text outside `$...$` math spans draws Unicode subscripts and superscripts (such as "x₁") as
  real baseline-shifted text, with a single-letter variable name in italic. The nabla "∇" is drawn
  from the bundled Computer Modern face. Before, a label with one of these characters fell back to
  a sans-serif face.
- Math spans space subscripts and slashes as TeX does: a script that a character follows gets
  the italic correction of its last letter and the TeX script space, and an italic letter after a
  slash keeps the bearing of a math italic face. "$V_j/V_{j,ds}$" has even gaps around the slash;
  the slash touched the subscript before.
- Tick labels of one axis share one decimal count, the fewest that write every tick exactly, and
  a whole number has none: "0, 0.5, 1" and "1.75, 1.80", never "0.0" or "1.8" beside "1.75".
  The fixed ticks of the SSO views follow the same rule: "0, 0.5, 1" on the sample purity and
  fraction axes, "0, 0.25, 0.50, 0.75, 1" on the item-size axes, "0.05, 0.10, 1" for tested
  option values, and "0.90, 0.95, 1" on the purity detail panels.
- The item-size axis of the SSO metric views (`IntervalSizeNormalized`, `ComponentMeasures`) has
  four tick intervals at every figure width, as in DesignOptPy ("0, 0.2, 0.4, 0.6"). Before,
  the full-width figure had a step of 0.1.
- Text and axis lines are black, as in DesignOptPy; they were #222222 and #444444. The values and
  names of the SSO batch views use the same text ink.
- The root `<title>` of every figure, the accessible name of `role="img"`, holds the plain figure
  title on one line, with the underscores of option names, or a description of the figure when
  it has no title. An untitled figure with several panels names every panel title. The title was
  empty for several figures.
- A legend key shows one marker per entry, centered in the key. A dashed key ends on a whole dash
  and shows at least two whole dashes; a short key scales its dash pattern. A dashed key with a
  marker shows three whole dashes, with a gap visible on each side of the marker.
- Subscripts in labels use the TeX script size (70 %), drop and kern, so they no longer touch the
  letter. Superscripts also use 70 %.
- Color-key end labels use the tick-label ink, and the labeled level edges of a color key share
  one decimal count; a whole level has none ("1.50, 2, 2.25"). When two different levels would get the same label, the labels take more
  digits until they differ, so levels on a large offset no longer all read "1×10⁶".
- Every panel of the surrogate views, the Bayesian progress view, and the 3D scene has a full
  accessible name, such as "fold 2: predicted f against observed f".
- `surrogate_validation_svg` draws the identity and residual panels of a regression under one
  title, with the error statistics once, below both panels.
- The support-vector key ring has the size of the drawn ring. The single-column SVM legend uses
  one column.
- The gradient arrow of the point-optimization views starts at the start design. It shows the
  gradient when at least half of it fits in the domain, otherwise the negative gradient. The key
  names the drawn direction. `GradientArrow::label` is now the name of the gradient.
- A view whose y tick labels share a ×10^k factor reserves a band for the factor above the data
  area. The factor no longer touches the legend or the title.
- The gradient-step views name the arrows "∇f" and "d" with italic variables, and split the norm
  note into two lines. The line-search axis reads "step size α".
- The surface view of `point_optimization_results_svg` names its projection, azimuth, and
  elevation in the note, and draws an open wire box without panes or grid lines. The objective
  background note reads "(lighter = lower)".
- The objective history of `point_optimization_results_svg` rings each feasible design in green,
  around its history marker, also the start design when its verdict is given.
- The line-search view (`line_search_progress_svg`) draws the selected trial as an open green
  ring with a small dot in its center, dashed when the criterion is unmet, so the trial marker
  stays visible. The legend key copies the plotted ring and dot. Its "iteration k: n trials"
  heading has the text color and the axis-label size.
- The Bayesian progress frames (`bayesian_frame_svg`) draw the new design as a larger, lighter,
  translucent diamond, so an earlier design below it stays visible.
- The normalized panels of `scalarized_objectives_svg` dash a line that covers an earlier one and
  give it open markers; its legend key shows the open marker.
- Infeasible regions use the hatch weight of DesignOptPy.
- The population stage views (`population_stage_svg`) draw a design on a panel limit as a whole
  marker, not a half marker cut by the panel edge. They center the stage legend over the data
  area.
- The SSO metric, batch, and region-evolution views draw a marker on a panel limit, such as a
  padding share of 0, as a whole marker above the axis line, not a half marker cut by the panel
  edge.
- The cross-validation panels (`cross_validation_svg`) are square, so the reference line is at
  45°. Fit notes write R² with a real superscript. The section views (`surrogate_sections_svg`)
  draw held-out training points with the DesignOptPy size rule.
- The result dashboard (`point_optimization_results_svg`) with the default `Grid` layout stacks
  its panels in one column at `FigureColumn::Single`, so the figure keeps the 340-pixel width.
- The population stage views at `FigureColumn::Single` are as wide as the column (340 pixels).
- The arrow names "∇f" and "d" of the gradient-step view stay inside the data area.
- The programming-solver dashboards mark each feasible record of the path.
- `TotalMeasure` of the SSO metric views marks the returned measure with a diamond when it
  differs from the last iteration, and keys the ring ("last iteration") and the diamond
  ("returned box"). With requirement spaces in use, a box run notes that the measure of an
  iteration is weighted by the sampled useful fraction, so trimming can raise it. A note states
  what the returned V is when it differs: the unweighted box measure, or the product of the
  returned region measures of a component run. The band between the two lines reads "decrease
  in V by trimming", not "trimmed away". Only equal values read "returned V = ... (= last
  iteration)", not "final", as in DesignOptPy: unequal values that round alike are written with
  the digits that tell them apart. A run without a returned measure has the note "returned V:
  not recorded".
- `IntervalBounds` writes "last iteration [a, b]", not "final [a, b]", in the text color. Its
  panels are about twice as high, and every marker is solid in its line color, as in
  DesignOptPy.
- The open "before trimming" marker of the item views is larger than the filled marker, so it
  stays a ring where both values are equal. The size-purity path keeps its first ring above the
  bottom axis. The zero line of `PaddingRatio` draws over the bottom axis. Callouts avoid text
  that a grid line crosses. Value labels of `NormalizedMeasureSample` and `TotalTimeElapsed` use
  the text color. The SVG title of `TotalTimeElapsed` names the figure, not the note of its
  lower panel.
- The item views (`ComponentMeasures`, `IntervalSizeNormalized`) draw a light item, such as
  component 2, as a dark casing under a core in the exact item color, also for the dashed line
  before trimming, so its hue differs from item 1.
- The option sensitivity view names the equal total of the joined runs "joined runs: N", not
  "all: N", as in DesignOptPy. The "other runs" key copies the drawn (open) state, and open
  context markers have a wider, darker edge.
- The batch cost view (`batch_comparison_svgs`) names the non-dominated runs in its note. Overlapping
  points with few runs share one label that lists the names from top to bottom, as in
  DesignOptPy; cluster letters remain for many runs. At full width the cost plot is a golden
  landscape (was 640 × 640); at one column it keeps the height of a history plot (was 83 pixels).
  An axis limit near a nice tick moves onto that tick, so no grid line stands beside the axis.
- `PerformanceComparisonFinal` gives its three panels equal data widths; the run names no
  longer narrow the first panel.
- The SSO batch and comparison views write the measure symbol in italics ("measure $V$").
- `diagnostic_svg` gives sparse markers only to a dense curve that shares its line style (solid
  or dashed) with another dense curve; a solid and a dashed curve already differ. The new
  `SeriesStyle::ScatterShape` sets the marker shape of a scatter series (Python: the `marker` key
  of a "scatter" series). The ellipse examples draw plain ellipses and the initial design as a
  cross above the box, as in DesignOptPy.
- A square panel of a fixed-height SSO-frame figure grows to the width of its cell, and a legend
  beside square panels stands next to them, with the block centered. The figure title then
  stands centered over the panels, not over the panels and the legend. The X-Ray projection
  export draws its scatter about twice as large, without the wide gap before the legend.
- A panel title of an SSO-frame figure wraps within the side of a square panel, not the width
  of its cell. When one title of a panel column wraps, every title of that column wraps, so the
  titles of one column have one form.
- Projection views (`projection_svg`, `grid_svg`) draw the dashed box-interval lines below the
  marks, without a white under-stroke, so the lines no longer cut the marks.
- The band outside the design space of a projection view has a gray outline on the top and right
  edges, as its legend key has, as in DesignOptPy.
- X-Ray projection exports title the result "Inside the solution box: n of m good (p %)", and the
  note says that the legend counts all shown samples and the title those inside the box, as in
  DesignOptPy.
- `truss_svg` takes `sign_names`; the keys read "<positive name> (solid)" and
  "<negative name> (dashed)". The truss application example writes "tension (solid)" and
  "compression (dashed)".
- The plane truss views (`truss_svg`, `truss_diagnostic_svg`, `truss_structure_svg`) put a
  narrow drawing under the title, at the figure center, so in a figure grid a panel with a color
  key keeps its title over its axes.
- `surrogate_svg` and `surrogate_residual_svg` with standard deviations draw open circles under
  the ±1 standard deviation bars, so a bar shorter than the marker stays visible. Their note puts
  each statistic on its own line and leads with the count: "8 of 8 observations (100 %) within ±1
  standard deviation". The surrogate regression example adds the residual view beside the identity
  view, where the bars have their own force scale.
- `LineLayer::ReferenceShape` ("reference-shape") draws reference lines below the data in one
  tone. The undeformed shape of a 3D truss view uses it, so all undeformed bars have one gray;
  bars behind the box center were lighter before.
- `TrussStructureOptions::fit_height` lowers a plane structure figure to its drawing. The
  movable-node truss figures use it, so they have no blank bands above and below the truss.
- Examples: the ellipse figures label their axes $x_1$ and $x_2$ in math italics; the component
  ellipse figure draws each one-variable component interval as a bar beside its axis in the
  component color and the product of the component requirement spaces in purple, as in
  DesignOptPy. The box ellipse figure notes which designs the requirement-space rule accepts
  and counts as useful, through the new `diagnostic_svg_with_note`. `sso_figures::variable_name` returns TeX markup (`$x_{1}$`). The truss case
  panels take the axis-label size for their titles. The candidate-region figures write their
  label rules as notes below the panels; the growth note states the design-space bounds, and the
  trim-grow-trim note says why a not acceptable sample can lie inside the drawn region. The
  solution-box projections name the rule that picks the requirement of a bad sample.
- `EvolutionLegend::notes` writes notes below the panels of an evolution figure.
- A view without axes that has a color key, such as a 3D truss or scene view, keeps room below
  the data area for the lowest key label. The "−20" label of the twelve-bar truss touched the
  figure edge.
- The joined-runs total of the option sensitivity view (`batch_sensitivity_svg`) ends at the last
  joined point. It no longer overlaps the "+n" note beside a reference marker at the same option
  value.
- The Bayesian progress frame (`bayesian_frame_svg`) keeps the band above the acquisition panel
  when its tick labels share a ×10^k factor. The factor no longer touches the last title line,
  and the frame keeps its size.
- A ring name of the population stage views (`population_stage_svg`) that is wider than its plot
  area breaks into two lines, as in DesignOptPy, and stays inside its panel. The differential
  evolution step name "r1, donor: step (...)" ran past the figure edge.
- The title of the population progress view (`population_progress_svg`) wraps to the figure
  width. A narrow figure no longer clips it at both edges. Animation frames reserve the most
  title lines of any frame, so they keep one size.
- The vertical label of an axis with an axis-break strip, in the SSO batch and comparison views,
  is centered on the strip and the main panel together, as in DesignOptPy, not on the main panel.
- A panel grid with one shared color key reserves the key band in every panel, so all panels keep
  one data width. The scalarized-objective projections and the pairwise dashboard panels use it.
  The scalarized-objective projections also share one left margin, so tick labels of different
  widths keep their data widths equal (except with `equal_aspect`, which sets its own widths).
- The note "final + n earlier records here" of a projection wraps to the width of the data area
  and stays inside it, in the muted note color. A narrow panel no longer clips it.
- A population stage view whose square panels are narrower than its columns, such as the 3 by 2
  grid of a 4-D swarm, fits the columns to the panels and centers the grid. A particle-swarm
  legend wider than the panels widens the two outer margins, not the columns. The wide empty strip
  between the columns is gone.
- The local view of a gradient step draws its grid, as in DesignOptPy. Every view with filled
  objective bands draws its grid lines above the bands and below the level lines.
- Scatter matrix (`scatter_matrix_svg`): only the first column holds vertical tick labels, so the
  inner columns keep a narrow gutter that still holds half of their widest horizontal tick label;
  each data area is at least 204 pixels wide (was 280-pixel panels). The histograms take the tick
  count of the scatter panels, so a column keeps one set of ticks.
  Markers shrink and fade with the sample count as in DesignOptPy. An empty track splits the
  design-variable block from the measure block. One count scale (0 and the peak count) marks the
  shared histogram range on one histogram, with room for its labels at every tick-label size, and
  a note names it; the per-histogram captions and the "count" name are removed. In the full
  matrix, the first row has no vertical tick labels.
- A count note ("records shown: N; omitted as nonfinite: M") appears only when a figure omits an
  item, and a figure of several panels writes at most one, centered at the legend size below
  them. It counts each source item once, also when several panels draw it ("omitted from at
  least one panel"), and wraps to the figure width; an animation reserves the lines of its
  longest note. The dashboard surface counts its grid values in a clause of that note, and an
  undrawn surface design counts as omitted. The panels no longer repeat a note with M = 0, and the
  panels of a population stage view keep no empty note line, so their data areas grow.
  Truss structure figures omit nothing and have no count note.
- Removed `ProjectionStyle::count_note` and the Python `count_note` style key: the note follows
  the rule above in every view.
- SSO callout leaders lie below the markers and the callout texts above them, so a leader never
  cuts a marker.
- An open marker (`GlyphPaint` without a fill) has no face, so two close rings both stay
  visible. A marker that needs a white face sets it explicitly.
- The population-progress figure writes its contour note as a footnote below the panels, in the
  note color and wrapped to the figure width, not as a second title line.
- The zoom caption of a static population-progress figure uses the text interpreter of the
  figure, so variable names such as `$x_{1}$` draw as math, and it wraps at spaces to the figure
  width. Before, it showed the raw TeX and could clip at both edges of a narrow figure.
- A 3-D scene wraps its count note to the figure width and reserves its lines, so the note no
  longer clips in a single-column figure with large legend text.
- A tile grid of 3-D component panels with a normalized camera writes "each axis normalized
  separately" once below the panels, not under each panel title.
- SSO callout leaders (`place_callouts`) weigh each marker that they cross or graze, without the
  cap of 3, and coincident markers count once. A leader through a dense marker cluster now ranks
  below a leader past one marker.
- `designopt-plotting` bundles CMU Serif Roman and Italic (Computer Modern Unicode, SIL Open Font
  License 1.1). PNG and GIF copies draw their text in it on every machine. Layout measures text
  with the glyph widths of these faces instead of a per-character estimate that was about 10 %
  too wide, so legend gaps are even and labels get the room they need. The `designoptrs` wheel
  carries the font license `OFL.txt` beside its other license files.
- The SVG font stack names `Liberation Serif`, `Nimbus Roman`, and `TeX Gyre Termes` before the
  generic `serif`, so a viewer without CMU Serif takes a narrower Times-like face, not DejaVu Serif.
- New `SvgPlot::with_embedded_font` (Python `SvgPlot.with_embedded_font()`) and the lesson option
  `--embed-fonts` (`RunOptions::embed_fonts`, default off) embed the CMU Serif glyphs that a figure
  uses as `@font-face` subsets, so the SVG shows the same font in every viewer. Default SVGs still
  name the font only.
- Figure sizes follow the shared size table of DesignOptPy at 100 pixels per printed inch: 10-point
  tick labels, legend entries, notes, and general text, 11-point axis labels and panel titles,
  12-point figure titles, 1.5-point data lines, 4.5-point markers, 0.8-point spines, and 0.5-point
  grid lines. A physical figure size converts at 100 pixels per inch, not 96.
- `style::FigureColumn::Single` is 340 pixels wide (3.4 inches), not 453, and scales text, data
  lines, and markers by 0.8 (8-point text). The new `FigureOptions::column` field carries the width
  class; `FigureOptions::with_shape` sets it. The Python `figure` dict takes a `column` key.
- Legend gaps and handle lengths are fractions of the legend text size (handle 1.6, handle gap 0.5,
  column gap 1.2, row gap 0.3), so a legend keeps its proportions at every size.
- Legends with several columns form a regular grid: each column is as wide as its widest entry, so
  handles and texts of one column align. Entries of unequal width are packed instead when the grid
  would need more rows. A grid whose columns are groups (the region and mark keys of
  `classifier_training_svg`, the headed box and component runs of an SSO comparison) lists its
  groups one after the other when it is wider than the figure. Every legend key is 1.6 legend
  sizes long.
- A legend glyph takes the radius of its plotted markers, so a key matches its data. This includes
  the rings and markers of the population stage views and the class markers of
  `classifier_training_svg` and `surrogate_sections_svg`, which were enlarged before. A marker
  under 0.7 of the table marker radius draws three glyphs along the key, also on a line key.
- A square grid of SSO panels (projection, candidate, evolution) with a fixed height is centered
  in that height by the frame, together with its legend.
- `population_stage_svg` takes `figure.width` as the width of the whole view: the grid columns share
  it. At full width, a view narrower than 300 pixels per column stacks its stages. `figure.height`
  only starts the layout; the content sets the view height, within the portrait limit of the
  full-width stage views. Pass twice the former panel width to keep a two-column view.
- `gradient_progress_svg` and `objective_progress_svg` take `figure.width` as the width of the whole
  view, not of one panel, so the default figure is 640 pixels wide, not 1280. Their panels stack in
  fewer columns when a column would be narrower than 300 pixels: a single-column pair stacks into a
  double-portrait figure 340 pixels wide, and an objective triangle that does not fit becomes the
  grid. Pass the former panel width times the column count to keep a wide view.
- A grid cell of `objective_progress_svg` grows when its legend needs more room, so the static
  view and every frame of a many-variable grid render at one size.
- The "local view" leader label of `gradient_progress_svg` stays inside the whole-space panel.
- SSO panel titles and row headings take the axis-label size, not a smaller one, and SSO notes take
  the legend size. The SSO run-history, comparison, and batch views follow their width class.
- Every title, axis label, legend entry, and note goes through one markup rule: a `$...$` span is
  mathematics (italic variables, upright words, `_{}` subscripts, `^{}` superscripts, and
  `\mathrm{}`), and a power such as `m^3` outside a span is a superscript. `\$` is a literal
  dollar sign that does not delimit a span. Before, only the SSO frame views drew mathematics spans.
- Default names are `$x_{1}$`, `$x_{2}$`, ... and `$f_{1}$`, ...: an italic letter with a subscript
  index, as DesignOptPy draws them, not `x1` or `x₁`. Built-in labels write their subscripts the
  same way (`$V/V_{box}$`, `$V_{k}/V_{k-1}$`, `$x_{r1}$`).
- Removed `ProjectionStyle::subscripts` and the Python `subscripts` style key: a `$...$` span now
  draws a subscript in every view. The X-ray projection export writes a name with script marks,
  such as `d_{1c}`, as upright mathematics (`$\mathrm{d_{1c}}$`), as DesignOptPy does.
- A 3D axis name that turns to read upward stands beyond the tick labels on the outward side of
  its edge, so it no longer crosses the tick labels when the edge is on the right of the box.
- Notes and count notes are dark grey (`#444444`) at the legend size and centered under the figure,
  as in DesignOptPy. This includes the panel grids of `cross_validation_svg`,
  `surrogate_sections_svg`, and `top_down_iteration_progress_svg`, the box note of a scatter matrix,
  and the `No finite results` note of an empty histogram. A note wider than the figure wraps after
  its separators, then at spaces; a panel grid no longer widens for its count note. A 3D scene with
  labels keeps its own wrapped lines above its count note for the count of labels left out because
  they overlap.
- An SSO panel title that is wider than its panel wraps onto two lines, and shrinks only when two
  lines still do not fit, to at least 8 points.
- Cross-validation markers follow the DesignOptPy point sizes: the table marker at opacity 0.9 up to
  40 rows, half its area at 0.6 up to 200 rows, and a quarter at 0.5 above. Each marker and its
  legend key have a darker outline, so overlapping predictions stay countable.
- A population stage legend stays inside its grid column. Before, a column of fixed width could
  center its axes further right and push the legend past the figure edge.
- An SSO panel reserves room above its top edge for the value written over an off-axis arrow, so
  the value no longer overlaps the legend or the panel title.
- The `FigureShape` docs state that the seven shapes are defaults that the views choose; any
  other size is fine when the caller asks for it or the content needs it, and 2:1 is the widest
  advised shape for a row of panels.
- The progress views take an `ObjectiveBackground` from `LandscapeGrid::background` instead of
  `ContourData`: `PairContour` is removed, and each background names its pair. Python:
  `LandscapeGrid.background(levels)` returns an `ObjectiveBackground`, and
  `objective_progress_svg(contours=...)` takes a list of them instead of `{"pair", "contour"}`
  dicts.
- The `scatter_matrix_svg` footer counts samples: all, shown, with a nonfinite value, and in no
  panel. It no longer reports marks over all panels, which counted one sample once per panel.
- `scatter_matrix_svg` takes a `MatrixLayout` instead of `lower_triangle_only`. `MatrixPairs`
  selects every pair (`Full`), each pair once (`LowerTriangle`, now with the diagonal
  histograms), or each measure against each design variable (`MeasureVariable`, as DesignOptPy
  `pairs="measure_variable"`). `measure_count` names the trailing measure columns; the square
  layouts tint the panels of a measure against a design variable. The Python function takes
  `pairs` ("full", "lower-triangle", "measure-variable") and `measure_count`.
- The diagonal histograms of a scatter matrix share one count range: 0 to the largest bin of any
  column.
- The surrogate examples write the data as two report-sized pictures, `data_scatter_designs.svg`
  and `data_scatter_measures.svg`, instead of one 1120-pixel matrix.
- Automatic axis ticks follow the rule of Matplotlib's `AutoLocator`: steps of 1, 2, 2.5, or 5
  times a power of ten, at most one bin per three tick-label heights on a horizontal axis and two
  on a vertical one, and at most 9 bins, also on the SSO frame axes. Continuous color keys follow
  the vertical rule. Every tick is labeled, and equal-scale axes share a step when one step fits
  both axes.
- The end labels of a continuous color key that are not whole numbers have at least the decimals
  of its tick labels: "1.80" beside "1.75", not "1.8" (#34). A whole end has none: "2" beside
  "0.5" and "1.5". On a key with a ×10^k factor, the ends are mantissas of that factor, like the
  ticks ("1.50", not "1.50×10^-5"), and the factor stands above the top end label instead of
  overlapping it.
- Automatic ticks near the ends of the floating-point range keep their nice steps: limits 0 to
  1e-307 or 0 to 1e308 get five ticks, not only the two ends.
- Numbers round to three significant digits before they choose their form, as in DesignOptPy:
  3609.5 reads "3610", not "3609", and 99960 reads "1×10^5".
- The end marker of a point-result design path is labeled "final design", not "final".
- `style::ITEM_COLORS` has eight colors: blue, cyan, yellow, purple, and the new constants
  `PERIWINKLE` (`#8888EE`), `DARK_BROWN` (`#664400`), `ULTRAMARINE` (`#1100EE`), and `MAUVE`
  (`#BB88AA`). Simulated protanopia, deuteranopia, and tritanopia keep every role pair at least
  CIEDE2000 11.5 apart, except blue and the good green (8.6 under tritanopia).
- New `style::ITEMS_PER_LINE_STYLE` (6): item lines change dash pattern after every six items, so
  items 7 and 8 are dashed and the first 24 items differ in color or dash pattern.
- The batch views and the SSO comparison views give up to eight runs their own item color, not a
  darker shade of a repeated color.
- New `style::INFEASIBLE_RING_COLOR` (`#77333C`, the bad red at half brightness) colors the rings
  of physically infeasible designs in the projections.
- The contour background runs from white to `#97A8BA` (`FIELD_HIGH`), with contour lines in
  `#6F7E8E` (`FIELD_LINE_COLOR`), so the bands stay visible on a light screen.
- The level key labels every level when the labels fit, else every n-th level with the smallest n
  that fits.
- The infeasible-region hatch of the point views is finer (6 px instead of 9 px).
- The gradient arrow of the gradient progress view has a short-dashed shaft (`3 2`) and a solid
  head, in the view and in its legend. The search direction stays solid. In the three-variable
  view, the dash applies after projection, so it also shows on arrows near the view direction.
  `Handle::VectorArrow` has a new `dash` field.
- Examples: the fifth UAV product takes the fifth item color (`PERIWINKLE`), not the dark grey of
  reference lines.
- `FigureShape` has seven shapes, named by side ratio and orientation: `DoubleLandscape` (2:1),
  `GoldenLandscape` (the default), `IsoLandscape` (the ISO 216 ratio, sqrt 2), `Square`,
  `IsoPortrait`, `GoldenPortrait`, and `DoublePortrait` (1:2). `Landscape` and `Portrait` are
  removed. At one column, `DoubleLandscape` gives the golden size. New constant `ISO_RATIO`.
- New `nearest_shape_height(width, natural_height)` returns the height of the nearest figure
  shape.
- Views whose height follows their content snap to the nearest figure shape: the SSO run views
  with three or more rows, the sensitivity, comparison, and final-value views, and the composed
  progress views. The rows scale to fill the shape, down to their minimum heights.
- The constrained progress view of two variables shows the design space on the left and the
  objective and violation histories stacked on the right. A population stage view of one
  variable pair uses a 2 x 2 grid.
- The examples save their figures in the seven shapes: `PANEL_SIZE` is 640 x 453 (ISO 216),
  side-by-side pairs are 2:1, and rows of three panels wrap into two rows.
- sso_metric_views: figure texts render $...$ mathematics (subscripts, superscripts, italic
  variables).
- sso_metric_views: the figures no longer print 'records shown: N; omitted as nonfinite: M'; a
  caption note names the iterations with nonfinite values. plotted and skipped are unchanged.
- sso_metric_views: TotalMeasure uses a logarithmic measure axis (power-of-ten ticks, at most 8
  decades) when all measures are positive and span more than a factor of 100, and always shows the
  cumulative-evaluation axis.
- sso_metric_views: off-scale values get thin arrows or one bracket, a dashed connector, and one
  caption note that names the series.
- sso_metric_views: item views of 7 to 24 items split into stacked panels of at most six items;
  IntervalBounds shows one swatch key and the trimmed-away band.
- sso_metric_views: NormalizedMeasureSample uses the 8-decade log range, fits the purity axis, draws
  open direction heads, and places callouts with leader lines clear of the path and markers.
- sso_metric_views: at one column, a view with one axes keeps axes at least 0.565 times the width
  high; stage colors follow the stage identity; TotalTimeElapsed uses the full width.
- sso_metric_views: value axes keep at least three ticks; legends
  are a centered block of left-aligned rows.
- New ProjectionData::grid_svg, EvolutionPanel::grid_svg, EvolutionLegend::region_labels,
  CandidateSliceData::layered_svg, and CandidateSliceData::layered_row_svg: several square panels
  below one legend.
- Figures of square panels place the legend directly above the panels, give every row equal gaps,
  and shrink the squares to fit the fixed height.
- Evolution and candidate region outlines are chained polylines, simplified in fractions of each
  axis span: no comb marks, and dashed outlines stay dashed.
- projection_svg draws bad marks above the valid dots; default mark areas follow the DesignOptPy
  marker sizes.
- Evolution grids share the axes of equal panels, label only the outer panels, and use five ticks on
  both axes.
- Examples: tutorial 02 names the sphere requirement; tutorial 09 draws component regions in one 2:1
  row; the growth example states the growth distance as a share of the design-space width; the
  data-to-model example writes subscripts.
- Batch evaluations, cost, and comparison measure views use the 1:1 shape with round measure ticks
  and iteration ticks every 1, 2, or 5; count axes drop thousands separators.
- Batch cost view: names avoid lines and each other, overlapping points share a cluster letter, and
  the cluster key with '(reference)' marks leads the footer; fronts are a light underlay and a dark
  dash-dot purity-1 front. A name keeps 2.5 points from the outer edge of the ring of each front
  run that it names.
- Batch evaluations view: named runs are drawn above grey context runs; context-run rings use the
  legend grey.
- End labels carry leaders, move below or above their end when they would cover lines, and start
  past the right edge.
- History views: runs with equal values alternate their markers along shared points, and a caption
  line explains it.
- Comparison legends use two columns, one per method; the range band follows crossings, stops at run
  ends, and continues into the peak panel.
- Purity path view: four small panels per row, cropped overview axis with equal data widths, and
  oriented arrowheads on the last long movement of each path.
- Final-value view: 640-pixel width (2:1), round measure ticks, faint row guides, and the last
  sample purity beside every dot.
- Option sensitivity view: equal total evaluations of all joined runs are written once; a gap above
  the purity panel keeps the '+n' note clear.
- Point progress views use one term per concept: 'design path', 'best-design path', 'final design',
  and 'accepted trial'. The accepted-trial entry names its recorded phase.
- line_search_progress_svg uses a symmetric-logarithmic step axis for wide step ranges and a
  logarithmic objective axis for wide positive ranges, starting at a power of ten. It adds 2 % step
  padding. curve_step_sizes spaces samples evenly on the shown axis.
- Gradient progress uses golden 2-D and ISO 3-D figures, azimuth -60 and elevation 30, and filled
  3-D arrow heads. It draws a true-size local-view window and marks the step end in the whole-space
  panel.
- Progress views draw the objective background as filled contour bands with thin slate level
  lines, and the note says "lighter = lower". The population and stage views draw the bands at
  half opacity under their markers. The legend sits directly above square design plots, and lower
  panels align at the bottom of their cells.
- Objective progress uses a square triangle layout with equal panel heights and outer tick labels
  only. It draws a wider cased path, an open final population above the casing, and the start below
  the recorded designs.
- Constraint progress tops an all-zero violation axis at twice the tolerance. The tolerance and
  off-scale start entries state their values. A heavier hatch keys the infeasible region.
- PopulationStageData has a new notes field and StagePanel has a new zoomed field. The zoom line
  moved from the title to the notes.
- Stage figures size each column to its content and take a figure shape. Grids and matrices with
  more than two rows scale their cells by 2.5 / rows.
- Differential-evolution stages name r1, r2 and r3 and draw the donor rule. When the donor ring lies
  on its base member, one callout gives the signed step.
- Population views use the same zoom, stack-count and footnote rules as DesignOptPy.
- The population matrix aligns its panels and sizes each column to its panels. Interior columns drop
  the tick-label gutter. The legend sits beside the top panel.
- Population views use upward triangles, the DesignOptPy star size, subscripted default names, grey
  contour lines with a note, and column legends.
- Ring halos no longer hide markers. Overlapping rings share one name. Names avoid markers, leaders
  and other names. Link and connector legend entries appear only when the lines have visible length.
- Particle-swarm stage views default to rows = ceil(sqrt(n)).
- scalarized_objectives_svg: each objective pair is drawn once. One key has a pointed end for a
  start value beyond the scale and uses a log scale for wide positive ranges. A note states the
  normalization, and automatic projection ranges are padded by 5 %. When earlier records lie
  under the final marker, the note 'final + n earlier records here' points to it.
- Dashboard: opaque surface triangles remove draw-order tears. Infeasible crosses are larger, with a white halo. Normalized panels use [-0.05, 1.05].
- pareto_archive_svg: centered headings and the legend entry 'archive design'. The archive is joined
  by a line only for at most 40 designs. Archived and not-archived final members are shown with
  counts. The magnification is measured on the drawn data area. The legend entries read 'final,
  archived (n)', 'final, not archived (n)', and 'archive, in first-objective order'.
- bayesian_history_svg: the incumbent line reads 'incumbent: best design so far', with open markers,
  and the new method BayesianHistory::incumbents_without_feasible_observation. The panels have equal
  data heights. The count note names the initial designs. PF-alone squares are larger, and the lower
  panel sits closer to its heading.
- bayesian_frame_svg: a shorter zero-acquisition note beside the selected-design lines, and the same
  legend order as Python.
- Learning progress: selected designs are open diamonds drawn last. The boundary label reads '(upper
  limit)' or '(lower limit)'.
- The design-variable summary, scalarized view and Bayesian history snap to the nearest of the seven
  figure shapes.
- Count notes name their units.
- classifier_training_svg takes an optional decision_region and draws the predicted sides under the
  training data, with a two-column legend, a closed frame, and hatch lines at least 0.1 inch apart.
  It outlines the rejected crosses in white.
- classifier_training_scene draws support vectors as open grey rings and rejected designs as
  crosses.
- CrossValidationPlotOptions::max_columns defaults to 5; fit metrics keep three significant digits;
  per-fold figures add a pooled-metrics footer; panel titles center on the data area; the count note
  appears only when a row is omitted.
- surrogate_sections_svg draws a thicker prediction line, lighter points, one legend dot, and no
  count note.
- TrussPlotOptions gains negative_linestyle (default dashed), mark_zero, sign_key, and scene_limits.
  Dashed members use width-scaled dashes with flat ends. Colorbar min/max markers are removed.
- TrussStructureOptions gains extra_legend, legend_only (key in rows of two), and scene_limits. The
  undeformed reference is dotted, at 0.75 of the area-scaled widths. A box layer has an
  outlined-rectangle key, and the 3-D wall key takes the shade of the drawn wall.
- engineering::truss_svg takes prescribed_displacements and node_forces and draws supports and
  loads. It draws the reference dotted, dashes negative members, and lists the sign keys last.
- The optimized truss reference is blue, and the initial truss is thinner (2.8 px). Count notes say
  'bars' and 'solution space layers'. One sample reads 'sampled truss'.
- Examples: truss case grids use a key cell, microstrain units, the azimuth -60 deg / elevation 30
  deg camera, and shared limits (one 3-D scene box). They mark zero-force bars, and the planar grid
  is square. Spatial movable-node figures are square. application_truss draws supports and the load,
  labels the colorbar 'axial force (N)', and magnifies displacements 500 times.
- designopt-plotting: ProjectionStyle gains requirement_shapes, engineering_ticks, outside_color,
  interval_label, box_label, items, notes (also drawn by ProjectionData::grid_svg), outside_label,
  legend_beside, grid, count_note and subscripts. MarkerOptions gains edge_shade.
- designopt-plotting: the projection legend lists the valid layer first and names the band outside
  the design space. It always lists the valid layer, with count 0 when no valid row is drawn.
- designopt-plotting: new `ProjectionStyle::box_shares` adds to the key of `projection_svg` the
  share of each class among the rows inside the solution box. The Python binding accepts
  `box_shares`.
- designopt-xray: above 1500 rows, a projection export keeps every mark, says in its note that the
  marks overlap, and, when rows lie inside the solution box, lists their class shares in its key.
- designopt-plotting: in a box without failures, projection_svg draws the failure marks that touch
  the outline from outside above it.
- designopt-xray: the projection export uses a square plot with a side legend, requirement shapes, a
  black solution box and SI-prefix ticks. A note gives the sampling, the bounds and the evidence
  caveat.
- designopt-xray: export titles give the count inside the solution box. A stored-data figure states
  the shown rows in its note.
- Python binding: ProjectionStyle and MarkerOptions accept the new fields.
- `DifferenceScheme` has `as_str`, `from_name`, and `ALL`.
- The UAV example `repair_seed` returns `InvalidInput` when `SeedRepairOptions::solver` has a
  changed `line_search_options`. The repair selects its steps with `line_search`.
- `GoldenSectionOptions`, `BacktrackingOptions`, and `LineSearchOptions` implement `PartialEq`.
- Modified Newton and trust region read their gradient from the Hessian samples only with the
  central `gradient_stencil`. A forward stencil now runs its own forward gradient sweep.
- The Python, C, C++, and Julia interfaces take a `hessian_differences` option for modified
  Newton and trust region: `"objective-four-probe"` (default), `"objective-two-probe"`, or
  `"gradient-differences"`. `HessianDifferences` has `as_str`, `from_name`, and `ALL`.
- `PlotOptions` is split into `FigureOptions` (title, size, item limit, text sizes, and markup)
  and `AxesOptions` (labels, limits, aspect, and scales). Views with one axes area take
  `figure, axes`. Views that lay out their own panels take only `figure`: the Bayesian, progress,
  population-stage, component-evolution, surrogate-calibration, box-history, and point-result
  views.
- `color_label` is a parameter of `heatmap_svg`, `truss_svg`, and `contour_svg` only.
- `box_history_svg` takes `coordinate_label` and `coordinate_limits` for the shared horizontal
  axis.
- `PointResultPlotOptions`, `ParetoArchivePlotOptions`, and `ScalarizedObjectivePlotOptions` have
  an `equal_aspect` field.
- The Python plot functions take `figure={...}` and, for views with one axes area, `axes={...}`
  in place of `options={...}`. `heatmap_svg` and `ContourData.svg` take `color_label=`, and
  `box_history_svg` takes `coordinate_label=` and `coordinate_limits=`. A key in the wrong dict
  raises `ValueError`.
- `box_history_svg` is `figure.height` tall: its panels share the height. Each data area keeps
  at least 60 pixels, so a figure with many variables can be taller.
- `candidate_slice_svg` applies `figure.max_points` to the drawn intervals or triangles and
  returns `InvalidInput` above it.
- `solve_linear_program` keeps pivoting in Phase II until its optimality certificate (the
  weak-duality gap and the multiplier residuals) passes. When no column is material but the
  certificate fails, it enters the column with the largest attainable gain, within the pivot budget.
  SLP and the simplex no longer report `NumericalError` when small LP gains add up past the
  certificate tolerance. Programs whose certificate passed keep the same pivots and results.
- New `XRayConfig::batch_across_pairs` option (default false), from DesignOptPy: a projection run
  draws every pair first and calls the model with batches of `batch_size` rows that span pairs, so
  the calls drop to `ceil(drawn pairs * samples_per_pair / batch_size)`. The samples and labels do
  not change, and the run is serial. The Python `XRayDomain` takes `batch_across_pairs`.
- New `XRayConfig::reuse_unchanged_projections` option (default false), from DesignOptPy. It
  replaces `XRayApp::set_reuse_unchanged_projections`: `reusable_pairs` and
  `compute_projections_reusing` copy no pair while it is false, and they copy only from a run with
  the same `batch_across_pairs`. The window sets both options in Settings.
- X-Ray workbooks read and write the `reuse_unchanged_projections` and `batch_across_pairs` rows
  of `Other Options`, which the reader rejected before.
- `LocalOptions` keeps only the controls that all four local gradient methods read.
  `QuasiNewtonOptions { local, curvature_tolerance }` and
  `ModifiedNewtonOptions { local, hessian_step, hessian_relative_points, hessian_differences }`
  hold the method-specific controls. `quasi_newton`, `modified_newton`, their
  `_with_line_search` forms, and `ConstrainedInnerSolver::QuasiNewton` take their own type.
  `gradient_method_with_constraints` takes a `GradientMethodOptions` in place of the method and
  options. Python `optimize_gradient` and `solve` raise ValueError, and the bridge returns
  `InvalidInput`, for `curvature_tolerance` without `method="quasi-newton"` and for
  `hessian_step` or `hessian_relative_points` without `method="modified-newton"`; the inner
  quasi-Newton options reject the Hessian keys. The `designoptrs.contracts` module adds the `QuasiNewtonOptions` and
  `ModifiedNewtonOptions` TypedDicts. Results do not change.
- `ConstrainedOptions` keeps only the controls that all five constrained methods read:
  `max_iterations`, `max_evaluations`, `gradient_step`, `jacobian_step`, `difference_scheme`,
  `retain_history`, `history_stride`, and `history_limit`. Each method options type holds its other
  controls. `PenaltyOptions`, `SlpOptions`, `SqpOptions`, and `MovingAsymptotesOptions` hold the
  final-check controls `objective_tolerance`, `objective_relative_tolerance`, `stationarity`,
  `typical_x`, `use_relative_step_size`, and `evaluation_batch_size`. `SlpOptions`, `SqpOptions`, and
  `MovingAsymptotesOptions` hold `gradient_relative_points`, `jacobian_relative_points`,
  `retain_derivative_records`, and `retain_derivatives`. `PenaltyOptions` and
  `AugmentedLagrangianOptions` hold `inner_solver` and `retain_inner_results`.
  `AugmentedLagrangianOptions` holds `stationarity_tolerance` and `complementarity_tolerance`. Its
  `objective_tolerance` is renamed `convergence_callback_tolerance`: the method has no
  objective-change stop, and the value only reaches a custom convergence callback. Defaults,
  validation, and results do not change.
- `SequentialOptions` is split into `SlpOptions` and `SqpOptions`. The SLP and SQP functions,
  `PointSolver::Slp`, `PointSolver::Sqp`, and `SequentialCompensationOptimizer` take their own type.
- New `SqpHessian` choice of `SqpOptions::hessian`. It replaces `use_bfgs`, `hessian_step`, and
  `hessian_relative_points`: `FiniteDifferences { step, relative_points }` (the default, with
  `DEFAULT_HESSIAN_STEP` and no offsets) or `DampedBfgs`.
- The constrained options of Python `optimize_constrained` and `solve`, and of the bridge, follow
  the new records. The `common` dict takes only `max_iterations`, `max_evaluations`, `gradient_step`,
  `jacobian_step`, `difference_scheme` (`"central"` or `"one-sided"`), `retain_history`,
  `history_stride`, and `history_limit`. The other controls are
  keys of the method dict. The SQP key `hessian` is one dict, `{"kind": "finite-differences",
  "step": ..., "relative_points": ...}` or `{"kind": "damped-bfgs"}`. A key that the selected method
  does not read raises `ValueError` (bridge: `InvalidInput`); before, SLP and SQP took each other's
  keys and every method took every common key. `designoptrs.contracts` replaces `ConstrainedOptions`
  and `SequentialOptions` with `PenaltyOptions`, `SlpOptions`, `SqpOptions`,
  `FiniteDifferenceHessianOptions`, and `DampedBfgsHessianOptions`.
- Family searches no longer trust an infeasibility claim of a caller `CommonDesignFinder`. A finder
  `CertifiedInfeasible` answer becomes the new `SearchOutcome::FinderInfeasible`. It still stops an
  assignment whose group is exactly the claimed subset, but by default it no longer prunes supersets,
  removes a clique edge, or counts as a failed commonality pattern.
- New option `trust_finder_infeasibility` (default `false`) of `GroupingOptions` and
  `FamilyOptimizationOptions` restores superset pruning from finder claims. A superset pruned this way
  has the outcome `FinderInfeasible` and the reason `CommonDesignReason::FinderInfeasibleSubset`. The
  Python, C++, and Julia interfaces take it as the `trust_finder_infeasibility` key of the grouping and
  family options, and a finder can also answer `"finder-infeasible"`.
- `RandomGroupingOptions` replaces its `work` record with `retain_history`, the one grouping control
  that random grouping reads. The `random_options` key `work` becomes `retain_history`.
- `FamilyFinalStatus` has the new value `FinderInfeasible` (`"finder-infeasible"`), and an assignment
  stopped by a finder claim has the evidence reason `SubproblemStopReason::FinderInfeasibleGroup`.
- `FigureShape::from_name` follows the choice-name rule, so `"Square"` selects `Square`, as
  `FigureColumn::from_name` does.
- `truss_diagnostic_svg` numbers every drawn member in 3D, also a member without a finite
  response, as in 2D.
- `truss_diagnostic_svg` checks the `deformed_options` line width only with displacements and the
  member-number font size only with `show_bar_numbers`, as `truss_structure_svg` does.
- `hartman3` uses the published weight 35 in row 4, column 3 (was 36). Its minimum is now -3.86278.
  Registered benchmark results that use Hartman (3D) change.
- `BayesianOptimizationResult::solver_status` always keeps the loop termination. A fresh final
  observation no longer copies `FinalFeasibilityFailed`, `FinalObjectiveThresholdFailed`, or
  `ObjectiveThreshold` into it.
- `StationarityOptions` has no `verify` field. The `stationarity` field of the method options is an
  `Option`; `None` skips the final stationarity check. The Python interface takes
  `"stationarity": None`.
- SQP rejects `initial_inequality_multipliers` and `initial_equality_multipliers` with
  `SqpHessian::DampedBfgs` or with `ConstrainedHessianModel::Objective`, which never read them.
- SQP rejects a `ConstrainedCallbacks::hessian` provider with `SqpHessian::DampedBfgs`, which never
  calls it.
- `BayesianIteration::acquisition_uncertainty_kind` has the new type
  `Option<AcquisitionUncertaintyKind>`, whose only value is `Latent`.
- `BenchmarkDefinition::compensation_is_a_space` is renamed `a_space_mask`.
- `ParetoSearchOptions::validate` checks the options without a box. `pareto_search` and
  `pareto_search_with_domain` call it first.
- `pareto_search_with_domain` returns `Evaluation` (was `InvalidInput`) for an objective vector
  with fewer than two entries or a changing length, as `pareto_search` does. Python
  `pareto_search_domain` raises RuntimeError (was ValueError) for it.
- Changed selection of the SVM hyperparameter search (`SvmClassifier`): every pair that ties the best search score (within `1e-12`) is refitted on all rows, and the refit with the best training balanced accuracy wins, then the larger `C`. The search no longer stops at the first perfect score. The selected pair, `search_score`, `search_trials`, `estimator_fits`, and predictions can change. Tradeoff: all trials run, and each tied pair costs one more fit.
- Added `SvmFitDiagnostics::training_score` (also in the Python binding and the bridge records): the balanced accuracy of a two-class fit on its training rows.
- Changed `SvmFitDiagnostics::kernel_scale` from `Option<f64>` to `f64`, because every fit sets it.
- Removed the `StepTolerance` and `IterationLimit` variants of `HyperparameterTermination` (and their `"step-tolerance"` and `"iteration-limit"` names in the Python binding and the bridge records). No fit reported them.
- Renamed the trait `LimitSamplingAcquisition` to `OptimalSamplingAcquisition`, because optimal sampling also calls it for exploration requests.
- Changed the error of `train_from_observations` for a NaN in the supplied initial responses from `Evaluation` to `InvalidInput` (a `ValueError` instead of a `RuntimeError` in the Python binding). Evaluator output keeps `Evaluation`.
- Moved the split and leaf settings of `RegressionTreeOptions` into the new `TreeGrowthOptions` (field `tree`), next to `seed`. `EnsembleTreeOptions::tree` is now a `TreeGrowthOptions`, so a forest has no unused per-tree seed. The `tree` option of an ensemble in the Python binding and the bridge rejects `seed`.
- `ModelSelectionOptions::validation` is now the new `ModelSelectionValidation`: the fields of `CrossValidationOptions` without `retain_folds` and `refit_all_rows`, which selection never used. In the Python binding and the bridge, these two keys of the selection `validation` option are now unknown-option errors. A `validation` option without `shuffle` now keeps the selection default `shuffle=False`; before, the binding parsed it with the cross-validation default `shuffle=True`, so the folds and the selection can change.
- An unknown `nonconvergence` option of optimal sampling and Bayesian learning, in the Python binding and the bridge, now names the canonical choices `'use-candidate', 'error'` in its error.
- The input errors of the lessons `surrogate_mapping_equivalence` and `product_family_*` now name the command-line flag, such as `--sample-count`, instead of the DesignOptPy keyword `sample_count`.
- `StencilStepSize::Automatic` infers a Hessian step from the second-derivative weights, `eps^(1/4)` for the default stencil, instead of the first-derivative weights. Automatic Hessian steps are larger and more accurate.
- `TrussResult::conditioning_estimate` is renamed `condition_number` (the Python key too), because the default exact method gives the condition number itself. `condition_method` still tells exact values from lower bounds.
- `TrussResult::condition_number` is an `Option<f64>`: `None` when the unscaled condition number leaves the `f64` range, where it was infinite. `conditioning_warning` stays true in that case.
- Tightened validation: `StencilDifferentiationPlan::from_group_values` requires a plan with `base_value`, because its group index selects a known base row. Without `base_value`, it returns `InvalidInput`; use `from_function_values`. Before, it ignored the group.
- `MappingResult::into_response` returns `(MappingResponse, Option<M>)` instead of a `Result`, because construction already excludes every failure.
- `CsvOptions` has no `rectangular` field. `read_csv` and `write_csv` take `rectangular` as an argument (a keyword in Python), because the numerical CSV functions always require a rectangular table. `read_numeric_csv` now reports a ragged table with its rectangular-table error, and the Python `options` of the numerical functions reject a `rectangular` key.
- Tightened validation: `workbook_model_data` and `read_workbook_model_data` return `InvalidInput` for a nonempty `quantity_columns` with a two-sheet workbook. The selection was checked only for duplicates and then ignored before.
- The fixed-coordinate bar-property evaluators report that every node coordinate must be finite for a definition with NaN movable coordinates, instead of a model message that suggested NaN placeholders were allowed.
- `QuantityOfInterest::new` gives the violation color `[238, 102, 119]` (#EE6677, was
  `[255, 0, 0]`), as DesignOptPy does. A workbook quantity without a color text or fill takes it.
- The Python `XRayDomain` constructor names the variables `x1`, `x2`, ... (was `x0`, `x1`, ...),
  as `XRayDomain.from_stored_data` does.
- `designopt_xray` exports `BundleEvidence`, the return type of `XRaySession::bundle_evidence`.
- `restricted_assignment_schemes` returns the empty partition for zero variants.
- Box SSO computes the geometry change only for an exploration batch that can converge, unless
  `save_geometry_change` is set. The record field is `None` more often.
- The common-design search checks the known designs before it returns for disjoint region bounds.
- Random grouping returns the accepted groups with the new `FamilyTermination::SamplingExhausted`
  and `FamilyStopReason::SamplingExhausted` (`"sampling-exhausted"`) when the sampler finds no new
  group, instead of an error.
- `BatchMetricSeries::run_status` is a required `BatchRunStatus` (box or component termination).
- `search_bounded` rejects sequential quadratic programming before it calls the evaluator.
- Python `box_sso_defaults` includes `trimming.workers`.
- Python `CandidateRegion.updated` and `region_trimming_candidates` have no `geometry_work`
  argument.
- `solve_linear_program_callbacks` takes no `initial` argument, and the Python function and bridge operation take no `initial_point`. The simplex never used it.
- Examples: the quadrotor cost fits (`motor_cost` and the others) take one `ArrayView1` of the property that sets the cost. `QuadrotorComponent::cost_column` names that property.
- Examples: `car_crash_good_geometry` reports a zero-area good region (limit force equal to `E/(d1 + d2)`) with its own message instead of calling the region empty.
- Python binding: choice errors list the canonical names (`backtracking-search`, `positive-infinity`, `whole-vector`, `ties-to-even`, `worst-case`, `line-search`, and others). `hessian_model` follows the choice-name rule, so `"Lagrangian"` is accepted. The direct-controls error names `method=sampling`.
- Python stub: removed `CandidateRegion.evidence_classification_rows` and `NativeEvaluator.evaluate`, which the binding does not provide.
- C++ example `lbfgs_callbacks` returns None at once when the evaluation ledger denies its probe.
- 3D scenes draw an open box as Matplotlib does: three grey back panes with grid lines at the
  labeled ticks, no near edges, and the labeled edges that Matplotlib chooses.
- 3D scene ticks keep zero and the end ticks, also at a box corner that two axes share, and each
  axis writes its labels with the fewest decimals that write all of them exactly, and none for a
  whole number ("−5, −2.5, 0"). An axis whose box edge projects to less than 40 pixels has no
  ticks and no name.
- 3D scenes paint each translucent surface in depth order with the markers, segments, and other
  surfaces that it overlaps on screen, by an exact overlap test of their footprints: a face is
  painted before a mark that lies in front of it over the whole overlap, and after a mark that lies
  behind it. A mark that crosses the face has no order. A face seen edge-on is ordered by its
  stroked edges. Faces of one surface that overlap on screen stay in one group, so a surface splits
  only where a mark must lie between two of its faces, and only one group strokes an edge that two
  groups share.
- 3D scenes size the view from the projected extent of the box and its text instead of a fixed
  room, so the box is larger in most figures.
- The 3D scene note reads only "each axis normalized separately", and only with
  `normalize_axes`. The camera angles and the hidden back faces are no longer written.
- New `Line3d::layer` (`LineLayer::Data` or `LineLayer::Reference`) sets the draw order;
  `Line3d::pattern` sets only the look. Reference lines are drawn below the data, and those behind
  the box center at 40 % opacity. Python: line key `layer` (`"data"` or `"reference"`).
- New `Point3d::opacity` and `Line3d::opacity`. Python: point and line key `opacity`.
- New `Point3d::marker` (`SceneMarker::Disc`, `Ring`, or `Cross`). Red points are no longer
  drawn as crosses on their own; callers choose the glyph. Python: point key `marker`.
- New `Point3d::role` (`PointRole::Design` or `PointRole::Mark`). The 3D count note counts
  design points only: "designs shown: N; omitted as nonfinite: M". Python: point key `role`.
- New `SceneLegendEntry::count`: a point entry adds the count of its points only when set.
  Python: legend key `count` (default False).
- Dotted lines scale their dots with the line width (w 2w), as dashed lines do (3w 2w), in truss
  figures and 3D scenes, so the dots of a wide line stay apart.
- 3D truss response panels dash the compression members, as the 2D panels do, mark zero-force
  members with open rings, and can show the sign key.
- Examples: the 3D figures set their glyphs, layers, and legend counts explicitly; the UAV
  assignment scenes draw the group starts as crosses.

## 0.1.0 - 2026-11-30

First release.
