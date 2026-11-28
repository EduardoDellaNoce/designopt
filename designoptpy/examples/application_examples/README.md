# Application examples: connect the code to physical systems

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Mathematical examples](../simple_examples/README.md)

These examples use physical variables, such as bar dimensions, crash forces, and drone component properties.
A **model** predicts responses, such as stress or acceleration.
A **requirement** limits an acceptable response.
Several scripts evaluate fixed designs before demonstrating optimization.
Read each model's assumptions and units before applying it to another physical system.

Each module has a callable `run()` entry point with inspectable return values.

- The default call runs the full example configuration of the module.
  The truss element-property study is the longest default run, then the drone product-family study, the continuous-area study, and the movable-node solution-space study.
  The spring study and the bead-slide study are shorter, but each default run still takes several minutes.
  The sections of the long studies give a fast first run: [truss element properties](#truss-element-properties), [truss movable nodes](#truss-movable-nodes), [drone](#drone-product-family), [continuous area](#continuous-area-stiffness), [bead slide](#bead-slide), and [springs](#springs-in-series-and-in-parallel).
- A script run and a plain `run()` call record the run in a new `RESULTS/<module>/<timestamp>/` folder below the current folder.
  The run first prints the path of this run folder.
- Run folders contain `Console Output.txt`, the figures, and input data, including the X-Ray workbook, without source copies.
  The X-Ray examples also write their `XRay-<timestamp>` export folder there.
- The continuous-area, bead-slide solution-space, and drone product-family studies and the three truss studies (element properties, movable-node optimization, and movable-node solution spaces) then show their summary figures.
  The spring study shows its component and comparison figures.
  The truss-cases lesson shows one figure per truss, and the hollow-bar restriction example shows one figure.
  The three crash studies show their figures.
  The X-Ray examples open the X-Ray window. The run ends when you close the windows.
  The three-bar truss, closed-form two-bar truss, two-link beam, drone-model, and seed-search examples and the bead-slide reference `engineering_applications.py` draw no figure.
- `results_folder=None`, or the script option `--no-save`, writes no file.
- `show_figures=False`, or the script option `--no-show`, opens no window. Only the fourteen scripts with figures or a window accept `--no-show`:
  `continuous_area_stiffness.py`, `bead_slide_solution_spaces.py`, `crash_box_solution_space.py`, `crash_score_landscape.py`, `crash_point_optimization.py`,
  `truss_analysis_cases.py`, `truss_bar_restrictions.py`, `truss_bar_property_solution_spaces.py`, `truss_movable_node_optimization.py`, `truss_movable_node_solution_spaces.py`,
  `springs_series_parallel.py`, `uav_product_family.py`, `xray_session.py`, and `xray_stored_data.py`.
- `keep_figures=True` keeps the figures or the X-Ray window open after `run()` returns.
- The [examples README](../README.md#what-a-run-saves-and-shows) describes these options in full.
- A debugger breakpoint in a run function lets you inspect each algorithm step.

| Example | Physical problem | What to expect |
| --- | --- | --- |
| [truss_analysis.py](truss_analysis.py) | Calculate displacement and stress in a triangular three-bar structure under a downward load. | Prints nodal displacements, bar stresses, and bar forces beside hand statics, and counts the sampled tube designs that meet the strength limits. `run()` also returns reactions and strains. Start with this application. |
| [truss_analysis_cases.py](truss_analysis_cases.py) | Calculate the response of five planar and spatial trusses, in millimeters and newtons. | Prints displacements, reactions, axial forces, geometric and constitutive strains, and stresses of each truss, with a hand-statics check of the two-bar truss. Saves and shows one three-panel figure per truss: the magnified deformation with supports and loads, the geometric strain, and the stress. |
| [truss_bar_restrictions.py](truss_bar_restrictions.py) | Which outer radii and wall thicknesses of a hollow steel bar under compression meet stiffness, mass, yield, and buckling requirements together? | Prints the accepted side and the start radius of each of the five requirement boundaries and how many of 1,000 sampled sections meet each requirement and all of them. Saves and shows one figure: the five boundaries and the band of sections that meet every requirement. See [Hollow-bar restrictions](#hollow-bar-restrictions). |
| [two_bar_truss_closed_form.py](two_bar_truss_closed_form.py) | Calculate the bar forces, reserves, mass, and tip displacement of a two-bar tube truss whose bar lengths are design variables. | Prints the six requirement measures of four reference designs and checks the closed-form bar forces and tip displacement against the stiffness solver. See [Closed-form two-bar truss](#closed-form-two-bar-truss). |
| [continuous_area_stiffness.py](continuous_area_stiffness.py) | Calculate the axial stiffness of two parallel bars whose cross-sectional area varies along each bar. | Runs a batch over division counts and sample counts. Each run searches box, planar-trimming, and corner-removal solution spaces for a stiffness within 10 percent of the initial design and checks each region with 1,000 independent validation draws. Prints each run with the normalized measure, termination reason, and validation purity of each method, then plots the measures, their tendency over the division counts, and sampled area distributions. It saves these figures and shows them when the study ends. |
| [truss_bar_property_solution_spaces.py](truss_bar_property_solution_spaces.py) | Choose the tube radius, wall thickness, and material of each bar of a fixed truss. | Compares box, planar-trimming, and corner-removal solution spaces for a tip displacement within 10 percent of the middle design, with three and with two variables per bar and several sample counts, and checks each region with 1,000 independent validation draws. Prints the normalized measure and the validation purity of each method, saves the regions of each bar, and shows the measures and the search times. The default run is very long; [its section](#truss-element-properties) gives a fast first run. |
| [truss_movable_node_optimization.py](truss_movable_node_optimization.py) | Place the free nodes of a truss for the smallest displacement, the smallest mass, or the best margins of both. | Solves three point-optimization problems, prints each optimum with its solver status, and saves and shows the initial and optimal trusses with their deformations. [Its section](#truss-movable-nodes) explains the combined score. |
| [truss_movable_node_solution_spaces.py](truss_movable_node_solution_spaces.py) | Find where each free node of a truss may move while the displacement or mass limit holds. | Compares a box solution space with component solution spaces, one region per node, draws the regions at their nodes and trusses sampled inside them, and saves and shows the figures. The default run is very long; [its section](#truss-movable-nodes) gives a fast first run. |
| [bead_slide_solution_spaces.py](bead_slide_solution_spaces.py) | How do box, planar-trimming, and corner-removal solution spaces of the heights of a bead-slide curve compare around the numerical minimum-time curve? | Prints the straight-line time, the numerical minimum time with the solver status, and the cycloid time with its solve evidence. Then it searches the three solution spaces from the minimum-time curve and prints the component measures, the totals, and the ratios to the box. It saves the summary figures (the curves, the box intervals, one region figure per component), the comparison views, the case figures, and `Results.json`, and shows the summary figures. The default run is long; [its section](#bead-slide) gives a fast first run. |
| [springs_series_parallel.py](springs_series_parallel.py) | Which stiffnesses of six springs, in two parallel branches of three springs in series, give a total stiffness between 3 and 5? | Searches one region per branch twice, with planar trimming and with corner removal, from the same random state, and prints the time, termination reason, component measures, and evaluated designs of each run. Saves and shows one 3D figure per branch with both regions and the comparison views. The default run is long (many minutes); [its section](#springs-in-series-and-in-parallel) gives a fast first run. |
| [two_link_beams.py](two_link_beams.py) | Calculate the tip displacement and mass of a two-link cantilever arm made of two I-beams, or of an I-beam and a tube. | Prints the responses and the physical feasibility deficits of five reference designs per model, the effect of the skip-infeasible option, and the closed-form cantilever check. See [Two-link beams](#two-link-beams). |
| [engineering_applications.py](engineering_applications.py) | Calculate gravity-driven bead motion and crash-energy absorption by two deforming structures. | Solves the bead's fastest-descent curve and prints analytical and numerical travel times. Import `car_crash_2d` or `car_crash_5d` to evaluate crash energy, peak acceleration, and deformation order. Import `car_crash_good_geometry` for the analytic region of good designs and its largest box, and `good_area_fraction` for the exact share of a force box that holds good designs. |
| [crash_box_solution_space.py](crash_box_solution_space.py) | Find ranges of the two crash forces whose combinations all absorb the energy, limit the acceleration, and keep the collapse order. | Grows a box solution space from a bad start design and compares it with the exact largest good box: area ratio, exact good share, and an independent sampled purity. Saves and shows the reference figure and the convergence views. See [Crash studies](#crash-studies). |
| [crash_score_landscape.py](crash_score_landscape.py) | Rank crash force designs by how far they stay inside the requirement limits. | Scores 100,000 Latin hypercube designs with normalized requirement margins, prints the good share and the best sampled design, and saves and shows a three-dimensional score figure. See [Crash studies](#crash-studies). |
| [crash_point_optimization.py](crash_point_optimization.py) | Find one crash design by minimizing the peak acceleration, and another by minimizing a requirement score. | Runs both point optimizations from a bad start, checks each candidate independently of the solver, and prints whether each candidate is valid and converged. Saves and shows score contours with both candidates. See [Crash studies](#crash-studies). |
| [xray_session.py](xray_session.py) | Classify crash designs by forces, vehicle mass, and deformation distances. | Evaluates two-variable projections of the five-variable design space with the adjacent workbook or another one (`workbook_file`), with an optional sample count per projection (`number_samples_per_plot`). A default run saves images and data in its run folder, then opens the X-Ray window and waits until you close it. |
| [xray_stored_data.py](xray_stored_data.py) | Explore crash designs from an existing campaign of model results. | Evaluates the crash model once, then filters and relabels its stored rows without further model calls. A default run saves the rows, images, and data, then opens the X-Ray window. |
| [quadrotor_uav.py](quadrotor_uav.py) | Calculate payload-carrying drone performance and catalogue compatibility. | Prints performance and physical feasibility responses for a reference design using adjacent catalogue snapshots. |
| [uav_seed_search.py](uav_seed_search.py) | Find a starting design (seed) that meets every requirement of a drone product. | Checks the stored starting design of five drone products, repairs the ones that fail, and prints whether each one qualifies. |
| [uav_product_family.py](uav_product_family.py) | Design a family of five drone products that share component designs. | Grows box and component solution spaces, searches which products share each component, compares the family cost with independent designs, saves `Results.json` and one checkpoint per product, and saves and shows the figures; `--redraw RESULTS_FILE` draws a saved run again. The default run is very long; [its section](#drone-product-family) gives a fast first run. |

From `designoptpy`, after [environment setup](../../README.md#installation-and-availability):

```shell
uv run python examples/application_examples/truss_analysis.py
uv run python examples/application_examples/truss_bar_restrictions.py
uv run python examples/application_examples/two_bar_truss_closed_form.py
uv run python examples/application_examples/continuous_area_stiffness.py
uv run python examples/application_examples/truss_bar_property_solution_spaces.py --fast-first-run
uv run python examples/application_examples/truss_movable_node_optimization.py --fast-first-run
uv run python examples/application_examples/truss_movable_node_solution_spaces.py --fast-first-run
uv run python examples/application_examples/bead_slide_solution_spaces.py --fast-first-run
uv run python examples/application_examples/springs_series_parallel.py --fast-first-run
uv run python examples/application_examples/two_link_beams.py
uv run python examples/application_examples/engineering_applications.py
uv run python examples/application_examples/crash_box_solution_space.py
uv run python examples/application_examples/crash_score_landscape.py
uv run python examples/application_examples/crash_point_optimization.py
uv run python examples/application_examples/xray_session.py
uv run python examples/application_examples/xray_stored_data.py
uv run python examples/application_examples/quadrotor_uav.py
uv run python examples/application_examples/uav_seed_search.py
uv run python examples/application_examples/uav_product_family.py --fast-first-run
```

The truss examples, the continuous-area study, the bead-slide example, the crash examples, the spring study, and the beam example need no external data.
Read tutorial 01 for design-to-response mapping.
Read tutorial 02 before searching for acceptable regions.
Each model function documents its input units and output columns.
Keep those units when modifying a design.

## Bead slide

- `engineering_applications.run()` returns the cycloid reference and its sampled-polyline travel time.
- It checks the endpoint distances, the tolerances, and the point count before it creates the run folder.
  An invalid input therefore raises `ValueError` and writes no file.
- Its root tolerances control the reference solve.
  The bracketed angle solve (Brent's method) converges for every valid endpoint, so `run()` has no iteration option.
  A stop at an iteration limit could only raise `RuntimeError`.
  `solve_brachistochrone` keeps its own `max_iterations` (default 100).
- Its separate `endpoint_tolerance` checks the reconstructed endpoint coordinates.
- `solve_brachistochrone` returns the evidence of its angle solve in `solution.evidence`, a `CycloidSolveEvidence`:
  the termination, the iteration and residual-evaluation counts, the signed endpoint errors, and the failed checks.
  `max_function_evaluations` caps the residual evaluations, and `callback` receives each evaluation as a `CycloidSolveStep`
  and stops the solve when it returns true.
  A stopped solve, or a cycloid that fails a check, raises `UnqualifiedCycloidError` (a `RuntimeError`), whose `evidence` holds the record.
- The bead-time grid uses quadratic horizontal spacing, with the shortest segments near release.
- The segment time `2*length/(v0+v1)` is exact on each straight segment under constant gravity.
  Only the polyline geometry of the smooth curve is approximated.

The solution-space study `bead_slide_solution_spaces.run()` makes the curve heights the design variables:

- `bead_slide_mapping()` joins the fixed start `(0, V)`, the fixed end `(H, 0)`, and `number_heights` free heights at
  `x_i = i*H/(N + 1)` into one piecewise cubic Hermite (PCHIP) curve, and returns its travel time on the quadratic grid of
  `interpolation_points` points. PCHIP adds no extremum between two nodes, so the curve never rises above its start.
  The polyline error of the time falls as the point count grows.
- A design is good when its travel time is at most `travel_time_limit`, by default the straight-line time.
  The model has no physical feasibility requirement, so every good design is valid.
- The study minimizes the travel time from the straight line with `optimize_quantities_of_interest` (SLSQP by default),
  solves the cycloid with its evidence, and prints the three times.
  No curve is faster than the cycloid, and the solver starts from the straight line, so the minimum time lies between the two other times.
- From the numerical minimum-time curve, it searches a box solution space and component solution spaces with planar trimming
  and with corner removal. Neighboring heights form components of at most `component_group_size` heights (1 to 3).
  Each search receives a copy of one generator, so all three start from the same random state (common random numbers).
- It prints the measure of each component region, the products, and their ratios to the box product.
  A component region can follow the good designs more closely than a box, so its product can be larger; a short run can also give a smaller one.
- The summary figures are `minimum_time_curve`, `box_solution_space_curve`, and one `component_solution_space_<j>` per component,
  with the comparison views in `ResultsComparison`. With a run folder, `case_figures` (default: on when a run folder exists)
  saves the metric views of each search in `ResultsBox`, `ResultsPlanarTrimming`, and `ResultsCornerRemoval` and closes them at once.
  All figures are saved in PNG and PDF.
- `run(**FAST_FIRST_RUN)` runs 20 iterations per phase with 50 samples per iteration instead of 200 and 100.
  `uv run python examples/application_examples/bead_slide_solution_spaces.py --fast-first-run` records this small study and shows its summary figures.
- Limits: the regions come from finite samples and certify nothing. Both phases run all their iterations,
  and the termination reason describes only the last batch.

## Truss

The truss solve assumes pin joints, axial bar action, linear elasticity, and small displacements.
Joint restraint, imperfections, bending, and large displacements can require a different model.

- A positive bar force means tension. A negative force means compression.
- The tube study compares compressive axial force with an ideal Euler buckling load.
- `run_tube_designs()` samples radius in metres and a dimensionless wall fraction.
  It then sets `thickness = radius * wall_fraction`.
  This parameterization avoids invalid independent radius and thickness draws.
- Material inputs use pascals (Pa) and kilograms per cubic metre.
- Stress-to-yield and buckling ratios have an upper acceptance limit of one.

`truss_analysis_cases.py` solves five trusses with the same model: a two-bar and a six-bar planar truss, and a three-bar,
a twelve-bar, and a six-bar spatial truss.

- Coordinates are in millimeters (mm) and forces in newtons (N).
  Every bar has the area 100 mm^2 and Young's modulus 210,000 MPa, so stresses are in MPa.
- The cases after the first are illustrative calculations, not qualified designs.
  The sixth bar of the twelve-bar truss comes from an unverified model sketch.
- The geometric strain uses the exact deformed bar lengths; the constitutive strain is `stress / E`.
  A bar without axial force can still show a small geometric strain when its ends move across it.
- `deformation_scale` (default 1000) magnifies the displacements in the figures only. It changes no result.

## Hollow-bar restrictions

`truss_bar_restrictions.py` studies one hollow circular steel bar (a tube) of length 1 m under an axial compressive force of 60 kN.
The outer radius `R` and the wall thickness `t` are the design variables. Lengths are in metres, forces in newtons, and stresses in pascals.

- Five requirements each give one equality boundary `t(R)`: stiffness (displacement below 1.5 times that of the reference section `R = 50 mm`, `t = 5 mm`),
  mass (below the mass of the reference section), yield (stress below the yield strength divided by 3),
  global (Euler) buckling (safety factor 10), and local (thin-shell) buckling (safety factor 20).
- A section meets the stiffness, yield, and buckling requirements with `t` above their boundaries, and the mass requirement with `t` below its boundary.
  Stiffness and strength want more area and mass wants less, so the sections that meet every requirement lie in a band between the boundaries.
- `thickness_boundaries(radius)` returns the five boundaries: closed forms for the area and Euler boundaries, and the root of a cubic for local buckling (Brent's method).
  NaN marks a radius without a boundary. A NaN boundary alone does not establish infeasibility:
  below its start radius every thickness meets the mass requirement, but no thickness meets one of the other requirements.
- `requirement_flags(samples)` marks which requirements each `[R, t]` row meets. A solid bar (`t == R`) or a wall thicker than the radius is not a valid sample.
- `compute_bar_restrictions()` draws 1,000 sections uniformly in `R in [0.01, 0.15] m` and `t in [0, 0.014] m` with seed 13 and computes the boundaries on 100 radii.
  The default run finds 62 sections that meet every requirement. A finite sample illustrates the band; it does not prove it.
- `BarRestrictionProblem` holds the bar, the material, the load, and the factors; the defaults are the steel study.
  `dataclasses.replace(BarRestrictionProblem(), young_modulus=70e9, poisson_ratio=0.33, density=2700.0, yield_strength=310e6)` gives an aluminium bar.
  The factors are illustrative, not calibrated design factors.
- Assumptions: linear elasticity, an ideal pinned-end Euler column, and the thin-shell local critical stress `E / sqrt(3*(1 - nu**2)) * t / R`
  without an imperfection (knock-down) factor. Near-solid sections do not meet the thin-wall assumption.
- A saved run holds `truss_bar_restrictions.png`, the arrays in `restrictions.npz`, and `Results.json`:
  the problem, the counts, the seed, and per requirement its accepted side, the start radius of its boundary, and the number of sampled sections that meet it.

## Closed-form two-bar truss

`two_bar_truss_closed_form.py` evaluates a two-bar tube truss in closed form.
Two bars meet at a tip at the horizontal distance `l` from a wall: the upper bar 0 carries tension and the lower bar 1 compression under a downward tip force `F`.

- Design rows are `[t0, D0, L0, t1, D1, L1]` in metres: wall thickness, outer diameter, and length of each bar.
  The lengths set the angles `arccos(l / L)` and the support heights.
- `two_bar_tube_truss(designs, upper_material=..., lower_material=..., force=..., tip_distance=...)` returns 29 named columns (`TWO_BAR_TRUSS_COLUMNS`):
  the yield and buckling reserves, the mass, the tip displacement, and 23 diagnostics such as the angles, the axial forces, and the compliance.
  `BarMaterial` holds Young's modulus, the density, and the yield strength of one bar.
- Impossible geometry raises `ValueError` for the whole call: a wall thicker than half its diameter, a bar shorter than `l`, or two horizontal bars.
  The model has no physical feasibility output, so bound the design space instead.
- The buckling reserve of the tension bar exceeds one and has no buckling meaning; it keeps the two bars in the same columns.
- `run()` evaluates four reference designs with a steel upper bar and an aluminium lower bar, `F = 1000 N`, and `l = 1 m`.
  It checks the bar forces and the vertical tip displacement with the stiffness solver `analyze_truss`.
  The truss is statically determinate, so both answers agree to rounding.
- Assumptions: pin joints, linear elasticity, small displacements, the undeformed angles, and ideal pinned-end Euler buckling.
- A saved run holds `Results.json`: the materials and the load, the column names, and per reference row its design, its 29 outputs, and the solver forces and tip displacement.

## Truss element properties

`truss_bar_property_solution_spaces.py` treats each bar of a fixed truss as a hollow circular tube.
The outer radius `r`, the wall thickness `t`, and the Young's modulus `E` of each bar are design variables.

- A material table relates the modulus to the density and the yield strength: steel, aluminium, titanium, and magnesium by default.
  `material_relation` interpolates linearly in the table sorted by modulus and gives NaN outside the table.
  Interpolation does not establish that intermediate materials exist.
- A design is good when its tip displacement lies within 10 percent of the displacement of the initial design, the middle of every interval.
  It is physically feasible when every wall is thinner than its radius and the truss has an equilibrium.
  Mass, stress ratios, and buckling ratios have no limit; they stay diagnostics, so a region does not certify the strength of its designs.
- Each bar is one component: `(r, t, E)` with three variables per element, or `(t, E)` with two, when the radius is fixed at the middle of its bounds.
- Each case, one variable count and one sample count, runs the box, planar-trimming, and corner-removal searches from the same random numbers (common random numbers).
  The iterations, the growth rate, and the trimming passes come from the topology catalogue `designoptpy.truss.bar_property_truss_study`.
  Each returned region is checked with 1,000 independent validation draws.
- The default study is the 12-bar spatial truss with three and then two variables per element and 100 to 500 samples in steps of 100:
  10 cases with 200 iterations per phase. It is very long, the longest example; the [run-time table](../README.md#relative-run-times) compares it with the other examples.
- After each case, `run()` prints the normalized measure of each method and one line per method with the termination reason, the validation purity, and its 95 percent Wilson interval.
- Summary figures: `MaterialDensity`, `MaterialYieldStrength`, `Truss`, and for each variable count `VariablesPerElement-<k>/NormalizedMeasure` and `VariablesPerElement-<k>/SearchTime`.
- With a run folder and `case_figures=True` (the default), each case also saves its case figures below `VariablesPerElement-<k>/Sample-<count>`:
  one figure `ElementSolutionSpace<i>` per bar with the box and both component regions in that bar's variables,
  the metric figures of each method (`ResultsBox`, `ResultsPlanarTrimming`, `ResultsCornerRemoval`), and their comparison (`ResultsComparison`).
  Each case figure is saved and closed at once, so it is never shown or kept.
- With a run folder, the figures are saved as PNG files, `Summary.csv` holds one row per method and case,
  and `Results.json` holds the settings and the values of every case and method.
- `run(**FAST_FIRST_RUN)` runs a reduced configuration: the 2-bar planar truss with 50 and 100 samples per iteration and 10 iterations per phase, four cases in all.
  The default study keeps the 12-bar spatial truss and its full budgets.
  `uv run python examples/application_examples/truss_bar_property_solution_spaces.py --fast-first-run` records it and shows its summary figures.
  It still takes more than a minute, and the export of the case figures takes more than half of that time.
  In each case of this run, the component regions are larger than the box, which is the lesson of the study.

## Truss movable nodes

Two scripts treat the coordinates of the movable nodes of a truss as design variables: a movable node is a node whose position a design chooses.
Both read a topology of the catalogue `designoptpy.truss.movable_node_truss_study` (seven trusses in millimetres, newtons, and kilograms).
They share the truss model, the requirement limits, and the truss figures of [truss_movable_node_figures.py](truss_movable_node_figures.py), a helper module without a script block.

The optimization lesson `truss_movable_node_optimization.py`:

- It solves three problems with one point solver (`solver`, default `"sqp"`, sequential quadratic programming):
  the smallest displacement and the smallest mass from the initial truss, and the best combined score of the displacement and mass margins from the displacement design.
- The combined limits are the responses of the initial truss, so a good design is neither more flexible nor heavier than the initial truss.
  A good design gets the score `-sqrt(margin_d * margin_m)`, the negative geometric mean of its margins.
- At the initial truss both margins are zero, and the score has no gradient there (a kink). A gradient method started there can stop with score 0.
  The displacement design has a positive displacement margin, so the combined problem starts there.
- Each problem prints its optimum and a status line. A combined score that is not negative prints a note.
- The figures show the initial truss, its deformation, and each optimal truss beside the initial truss, without and with both deformations.
- `max_iterations` sets the iteration limit of each problem, and `max_evaluations` its budget of model rows.
  With `solver="genetic-algorithm"`, `seed` seeds the population.
- The default topology is `16-coordinate-planar`; SQP then runs up to its default of 100 iterations per problem.
  `run(**FAST_FIRST_RUN)` stops each problem after 5 iterations.
- Minimum-mass designs approach ill-conditioned geometries with short or nearly parallel bars, and the truss model then warns ("truss conditioning").
  The warning is a truthful model signal, so the lesson does not filter it.

The solution-space study `truss_movable_node_solution_spaces.py`:

- The coordinates of each movable node form one component, so each node gets its own region, and the position of one node does not restrict the others.
- `studies` selects the requirement studies: displacement (the default), mass, and displacement and mass.
  Each study limits its responses to those of the initial truss.
- Each study runs a box search and the component methods of `component_methods` (default: planar trimming) from the same random numbers,
  with the iterations and growth rates of the catalogue. `validation_samples` (default 0) checks each region with independent draws.
- `reference_searches=True` first runs one genetic-algorithm search per study, for comparison; the references do not change the limits.
- Truss figures, the summary figures: `InitialTruss`, and for each study `TrussResult<Label>/InitialTrussBoxComponent` with the box and the regions drawn at the nodes that they move,
  and `TrussResult<Label>/InitialRandomTrussComponent<k>` with a truss sampled inside a region and its deformation (`random_truss_count`, default 3).
  `<Label>` is `Displacement`, `Mass`, or `DisplacementAndMass`. With reference searches, the reference designs get their own truss figures.
- The comparison of the methods (`PerformanceComparison<Label>`) and, with `case_figures=True`, the metric figures of each method (`Performance<Method><Label>`)
  are saved and never shown.
- The default study, the 36-coordinate spatial truss with 300 iterations per phase, is very long; the [run-time table](../README.md#relative-run-times) compares it with the other examples.
  `run(**FAST_FIRST_RUN)` uses the 4-coordinate planar truss with 10 iterations per phase.

Figures of both scripts:

- The box is neutral grey, the planar-trimming regions purple, the corner-removal regions cyan, the sampled trusses yellow, and an optimized truss blue.
  Each deformation is magnified 25 times.
- The legend sits outside the axes on the right, so it covers no bar and no region; the figure is wider by the legend width.
- A spatial figure in a saved run also gets a rotating view: one camera turn of 150 frames, saved as a GIF file beside the PNG file.
  `rotating_views=False` turns it off. `rotation_video=True` adds a video; it needs the external program FFmpeg.
- A design whose truss has no equilibrium is drawn without deformation, with a printed note.
- With a run folder, `Summary.csv` holds one row per problem (lesson) or one row per study and method (study).
  `Results.json` holds the settings and the values of every problem (lesson), or of every reference search, study, and method (study).

## Continuous-area stiffness

The model `two_bar_continuous_area_stiffness` treats a sampled area distribution as the design.

- Piecewise cubic Hermite interpolation (PCHIP) rebuilds the area of each bar from equally spaced samples.
  PCHIP creates no new extremum, so positive samples give positive areas.
- The trapezoidal rule integrates the axial compliance `1/(E*A)` along each bar.
- The reciprocal compliance is the bar stiffness, and the stiffnesses of parallel bars add.
- Increase the integration point count until the stiffness stops changing.
  Sharp area minima make the integrand `1/A` peak, so the rule needs many points.
  For 4,000 random designs with four area values per bar, 1,000 points gave the labels of a 20,001-point reference for all but one design, and 50 points changed 46 labels.

The default study of `run()` is a batch:

- Each combination of a division count (area values per bar), a sample count, and a seed is one run.
  The defaults are the division counts 1 to 4, the sample counts 100 to 500 in steps of 100, and the seed 4: 20 runs.
- The runs are independent: each builds its own evaluator, options, and generators from its seed.
  `workers` (default 1) runs them in a process pool; the study record is the same for every worker count.
  The run lines then print in run order as the results arrive, and the progress records of the searches stay in the worker processes.
  Each run line reports the time that its run took in its worker process.
  In one measurement, 6 runs with 20 iterations per phase took 28 s with four workers instead of 46 s.
- Each run searches the box, planar-trimming, and corner-removal solution spaces with 50 exploration and 50 consolidation iterations.
  In one measurement with 4 divisions and 500 samples, 200 iterations took about 6 times as long and gave smaller regions with higher validation purity.
  Component searches use 1,000 to 10,000 padding rows per iteration.
- 1,000 integration points per bar, a stiffness within 10 percent of the initial design, and 1,000 validation draws per region.
- The default study is a very long run; the [run-time table](../README.md#relative-run-times) compares it with the other examples.
- After each run, `run()` prints the run time and one line per method: the normalized measure, the termination reason, and the validation purity with its interval.
  With the default `logging_level="debug"`, each search writes the label counts and the purity and measure of every iteration; direct execution displays them.
- After the runs, `run()` plots the summary figures: one measure figure per division count (normalized measure against sample count, logarithmic axis),
  the tendency figure (largest component measure divided by the largest box measure, for each division count),
  and one area figure per division count with `random_truss_count` trusses drawn inside the corner-removal region of the last run.
- With a run folder and `case_figures=True` (the default), it also saves the case figures of each run:
  the region of each bar (at most three divisions), the metric figures of each method, and their comparison.
  A run has about 40 case figures. Each one is closed as soon as it is saved, so it is never shown or kept.
  Without a run folder, the case figures are not plotted. `case_figures=False` saves only the summary figures.
- With a run folder, the figures are saved in PNG and PDF, `Summary.csv` holds one row per method and run,
  and `Results.json` holds the settings and the values of every run and method.
- After the run folder closes, `show_figures=True` (the default) shows the summary figures. The call returns when you close the windows.
- `keep_figures=True` keeps the summary figures open after the call and returns them in `study.figures`.
  They are pyplot figures; close them with `matplotlib.pyplot.close(figure)`.
  With the default `keep_figures=False`, `study.figures` is empty.
- With `results_folder=None`, `show_figures=False`, and `keep_figures=False`, no file, window, or returned record uses a figure, so `run()` plots none.
  This also skips the region sampling of the area figures.
- The searches use selected policies, not calibrated optima: adaptive growth with a target accepted fraction of 0.8,
  one trimming pass in ascending score order, no leanness, the advanced shape construction in both phases,
  measure estimates from twice the definition rows, and a corner redundancy proof at every 20th cut-adding update.
  The single pass and the cadence 20 do less work than the library defaults and can return other regions.
- `run(**FAST_FIRST_RUN)` runs a small study: one and two area values per bar, 100 samples, 10 iterations,
  100 to 1,000 padding rows, 200 validation draws, and 100 drawn trusses.
  With two area values per bar, the methods already return different regions.
  `uv run python examples/application_examples/continuous_area_stiffness.py --fast-first-run` records this small study and shows its summary figures.
  Add `--no-save` and `--no-show` for a short run with no file and no window.

Validation in `run()`:

- `run()` checks each returned region with `designoptpy.sso.estimate_solution_space_purity`.
- The keyword `validation_samples` sets the independent draws per region. The default is 1,000, and `0` skips the check.
- Each method uses a new validation generator with the seed `(seed + 104729) % 2**32`.
- The `validation` of each method reports the empirical purity with a 95 percent Wilson interval.
  The empirical purity is the fraction of valid designs among the in-region draws.
  The box is checked with draws from the box; a component region is sampled one component at a time inside its region, so all its draws are evaluated.
- A finite sample estimates the purity. It does not prove that every design in the region is good.

## Springs in series and in parallel

`springs_series_parallel.py` compares two region geometries of component solution spaces on a spring network.

- Six springs form two branches of three springs. The springs of a branch act in series and the branches act in parallel.
  `series_parallel_stiffness(stiffnesses, branches)` returns `k_total = sum over branches of 1 / sum(1 / k_i)`:
  compliances add in series, and stiffnesses add in parallel.
  It rejects a stiffness at or below zero and branches that do not use each spring exactly once.
- A good design has `3 <= k_total <= 5`, with each stiffness in `[1, 30]`. The model has no physical feasibility requirement.
  Each branch is one component, so the component solution space is the product of two three-dimensional regions.
- `run()` searches from `k = 5` everywhere twice, with planar trimming and with corner removal.
  Each search receives a copy of one generator, so both start from the same random state (common random numbers).
  The settings of `spring_study_options()` differ only in the region type: 300 samples, 50 + 50 fixed iterations, growth rate 0.1 with adaptation,
  at least 1,000 padding rows, no leanness, advanced shape samples, `reduced` trimming passes, and the score order ascending then descending.
- It prints per run the time, the termination reason, the two component measures, and the evaluated designs.
- Figures: `component_solution_space_1` and `component_solution_space_2` with both regions of one branch in 3D (grid step 0.02),
  the metric figures of each run in `planar_trimming` and `corner_removal` (saved and closed at once), and the comparison views in `comparison`, all in PNG and PDF.
  `evolution_iterations=(47, 48, 49, 50)` adds the evolution of the corner-removal regions in `evolution` (PNG); it takes several more minutes.
  The component, comparison, and evolution figures are shown.
- The default run is long (several minutes); the [run-time table](../README.md#relative-run-times) compares it with the other examples.
  `run(**FAST_FIRST_RUN)` runs 100 samples with 5 + 5 iterations.
  `uv run python examples/application_examples/springs_series_parallel.py --fast-first-run` records it and shows its figures.
  Smaller settings reduce work and can change solution quality.
- A saved run holds `Results.json`: the settings, and per run the method (`planar` or `corner`), the time, the termination reason,
  the final component measures, the evaluated designs, and the iterations.
- The regions come from finite samples. They do not prove that every design in them is good.

## Two-link beams

`two_link_beams.py` holds two models of a two-link cantilever arm, in millimetres, newtons, megapascals, and tonnes.

- Two links of 300 mm form one cantilever: link 0 is clamped at the wall and link 1 reaches the tip, where a 50 N force acts downward.
  Both links are aluminium: Young's modulus 70e3 MPa and density 2.7e-9 t/mm^3.
- `two_link_ibeams(designs)` takes the columns `[w0, W0, w1, W1]`: web thickness and flange width of two I-beams of height 40 mm with 3 mm flanges.
  `two_link_ibeam_and_tube(designs)` takes `[w0, W0, r1, R1]`: an I-beam at the wall and a tube with inner and outer radius at the tip.
- Performance: the tip displacement (mm, downward) and the total mass (t).
  Physical feasibility: one deficit per link, `w - W` or `r - R`; a value at or below zero is physically feasible.
  `+inf` marks an impossible section: a dimension at or below zero, a negative inner radius, or a tube without wall area.
- `skip_infeasible=True` (the default) solves only the physically feasible rows and gives `+inf` to the others.
  `skip_infeasible=False` also solves a web wider than its flange, for trends beyond the boundary, and raises `ValueError` for an impossible section.
- Method: two Euler-Bernoulli beam elements share the interface coordinates, the clamp removes the wall coordinates, and one stacked solve gives the tip displacement.
  It equals the closed form `F*L**3/(3*E) * (7/I0 + 1/I1)`, which `run()` prints beside it.
  The model neglects shear deformation and assumes small elastic bending.
- A saved run holds `Results.json`: the constants, and per model the designs, the responses, the deficits, the closed-form displacements, and the responses without skipping.

## Car-crash workbook and figures

[data/XRayInputCarCrash.xlsx](data/XRayInputCarCrash.xlsx) configures the X-Ray
example's variables and requirements.
The script resolves this path relative to its own file, so another working directory does not change the input location.
`workbook_file` selects another `.xlsx` or `.ods` X-Ray workbook; the run copies it into the run folder under its own name.
The crash model is fixed, so the workbook must declare five design variables `[F1, F2, m, d1, d2]`, one impact-speed parameter,
and three quantities of interest, in this order.
Both X-Ray examples check these counts before they create a run folder and raise `ValueError` for another workbook.
`number_samples_per_plot` replaces the workbook sample count of each projection (1,000 in this workbook);
`None`, the default, keeps the workbook value. More samples show smaller bad regions and cost more model evaluations.

A default run, from the script or from a plain `run()` call, records a new `RESULTS/xray_session/<timestamp>` run folder below the current folder.
The run folder holds:

- `Console Output.txt`, a copy of the console output;
- a copy of the workbook;
- one `XRay-<timestamp>` export folder with the combined projection figure `projections.png`,
  one Portable Network Graphics (PNG) image per projection at 300 dots per inch (dpi), `results.csv`, and `data.npz`;
- `Results.json`, written last, with the settings, the projection count, and the name of the export folder.
  The run prints `Results: <path>`.

After the run folder closes, the run opens the X-Ray window, a Qt window of the graphical user interface (GUI).
The run ends when you close the window.
The Save command of the window writes later exports into the same run folder.
To evaluate without a display or files, import the function from a Python session in `designoptpy`:

```python
from examples.application_examples.xray_session import run

result = run(results_folder=None, show_figures=False)  # Evaluate without files or a window.
```

This call evaluates the projections directly through the session.
It does not import the X-Ray application or its Qt toolkit.

- `results_folder` sets the parent of the run folder. `None` writes no file.
- `show_figures=False` opens no window. A run that saves still builds the window to draw its exports, but does not show it.
- `keep_figures=True` keeps the window open after `run()` returns, and returns its controller in `result.controller`.
  With `show_figures=True`, the window opens and `run()` returns without waiting.
  With `show_figures=False`, the window stays hidden until you call `result.controller.show()`.
  Call `result.controller.close()` to release the window.
  A kept window responds only while a Qt event loop runs, for example at an IPython prompt after `%gui qt`.
- The script options `--no-save` and `--no-show` select `results_folder=None` and `show_figures=False`.

Pass `monitor=1` to open the window on monitor 1 instead of the workbook monitor (monitor 2 in this workbook).
`monitor=None`, the default, keeps the workbook value.
With fewer connected monitors, the window opens on the last connected monitor.
The returned `result.domain.monitor` records the requested number.
Both X-Ray examples accept this option.
The [X-Ray application README](../../apps/designoptpy-xray/README.md) explains the controller, readiness, and exports.

The stored-data example draws 50,000 designs by default and evaluates the crash model in one batch.
Its X-Ray session has no model.

- Each projection shows the stored rows whose other coordinates lie inside the solution box.
- Different projections can hold different counts, including zero.
- Requirement edits relabel the same direct responses.
- Optimize trims the box using stored evidence and evaluates no new designs.
- Untested designs between the rows have no result.
  An empty plot area therefore does not establish that its designs are good.

```python
from examples.application_examples.xray_stored_data import run

# No files or window.
stored = run(number_rows=2_000, rng=5, results_folder=None, show_figures=False)
print(stored.sample_data.design_samples.shape)
stored.session.optimize(rng=5)
stored.session.evaluate_projections(rng=5)
```

A default run records a new `RESULTS/xray_stored_data/<timestamp>` run folder and then opens the X-Ray window, as `xray_session.py` does.
The run folder retains all source designs and responses in `stored_samples.npz`.
The file sits beside the copied workbook, the console log, and the `XRay-<timestamp>` export folder.
Last, the run writes `Results.json` with the settings, the projection count, and the name of the export folder,
and prints `Results: <path>`.
The stored-data `run()` accepts the same output options as the session example.

## Car-crash requirements and models

The workbook defines the initial bounds and requirements:

- Blank initial solution bounds select the central half of each design range.
- Unavailable lower limits for energy and deformation order remove only those lower bounds.
  Both requirements remain active with upper limits of zero.
- The acceleration requirement needs the peak acceleration `max(F1, F2) / mass` in `[0, 320] m/s²`.
  Under the intended collapse order `F1 <= F2`, the peak acceleration is `F2 / mass`.
- The energy response is signed kinetic energy minus available absorption work.
  A negative value means absorption margin.
- The deformation-order response keeps `F1 - F2`.

The crash models support ordinary engineering magnitudes in double precision, such as the workbook ranges.
They use the plain formulas `0.5*m*v0**2 - F1*d1 - F2*d2`, `max(F1, F2) / m`, and `F1 - F2`.

- Forces, critical displacements, and speed must be nonnegative, and mass must be positive.
- `car_crash_2d` requires positive critical displacements.
- An input outside these ranges raises `ValueError` that names the parameter.
- A response that is not finite raises `ValueError` that names the response.
  An example is a product that overflows.

`car_crash_good_geometry(system_parameters, maximum_acceleration)` is the analytic reference of the two-variable crash.
It returns the force polygon of good designs and its largest axis-aligned box.

- A good design meets every performance requirement. The model has no physical feasibility requirement.
- The good forces absorb the kinetic energy, keep `F1 <= F2`, and stay below `mass * maximum_acceleration`.
- A caller that needs an initial design states its choice, for example the box center.
- Compare a computed box solution space with this exact box.
- An acceleration limit that cannot absorb the energy gives an empty region and raises `ValueError`.

`good_area_fraction(geometry, box)` returns the exact share of a force box that holds good designs.

- The share is `area(box ∩ good polygon) / area(box)`, in `[0, 1]`. It is the purity of the box without sampling error.
- A box with a zero-width side has no area, so the share is `None` (unavailable).
- The good region is an intersection of half-planes, so its polygon is convex.
  Clipping it with the four half-planes of the box (Sutherland-Hodgman clipping) gives the exact intersection,
  and the shoelace formula gives its area.

## Crash studies

The two-variable crash has a known region of good designs, so its studies compare computed results with exact ones.
The defaults are `[m, d1, d2, v0] = [2000 kg, 0.3 m, 0.3 m, 15.6 m/s]`, the force design space `[1e5, 1e6] N` for both forces,
and the acceleration limit `32*9.81 = 313.92 m/s²`.
The largest good box is then `F1 in [294480, 516720] N`, `F2 in [516720, 627840] N`.

`crash_box_solution_space.run()` grows a box solution space with box Solution Space Optimization (SSO).

- The search starts at the zero-volume box at `[405000, 405000] N`.
  This start is the tip of the good triangle rounded down; it keeps a remaining energy of 360 J, so it is a bad design.
- Each phase, exploration and consolidation, runs `iterations_per_phase=20` iterations of `samples_per_iteration=100` designs,
  with the fixed growth rate `growth_rate=0.2`. The search evaluates 4,000 designs.
- The run prints the box with its area as a percentage of the largest good box, its exact good share, the termination reason,
  the evaluated designs, and an independent sampled purity of `validation_samples=2000` new uniform designs with its 95 percent Wilson interval.
- No box of good designs is larger than the largest good box.
  A box above 100 percent of its area therefore holds bad designs, and its exact share is below one.
  The default run (seed 5) gives 102.2 percent and a good share of 99.92 percent: the box crosses the order line `F1 = F2` at its lower right corner.
- A saved run holds `solution_box.png` (the border of good designs, the box, the largest good box, and the start)
  and the convergence views in `metrics`. The measure view draws the area of the largest good box as a reference line.
  Last, it writes `Results.json` with the settings and the numerical outcomes and prints `Results: <path>`.
- `run(iterations_per_phase=0)` returns the start box, whose share is unavailable.
- The box comes from finite samples. It does not prove that every design inside is good.
  The exact share is available only because this model has a known polygon of good designs.

`crash_score_landscape.run()` ranks designs by a requirement score.

- It evaluates `number_samples=100000` Latin hypercube designs of the force box in one batch.
  A Latin hypercube divides each force range into equal intervals and places one force value in each interval.
- Each signed margin is divided by its normalization factor, by default `[5.3e5 J, 313.92 m/s², 1.7e6 N]`.
  The factors make unlike units comparable; they are illustrative choices, not uncertainty estimates.
- `designoptpy.core.deficit_to_label_score` gives a good design the negative geometric mean of its margins
  and a bad design the Euclidean norm of its violations. Good designs score at most zero, bad designs above zero.
- The run prints the good share and the best sampled design, the row with the smallest score.
  The default run (seed 4) finds 6,208 good designs (6.2 percent) and the smallest score -0.09517 at `(4.066e5, 5.557e5) N`.
- Analytic reference: the smallest score of a good design lies at `F1* = E/(2 d1) = 405600 N` and `F2* = (2 M + F1*)/3 = 553760 N`,
  with the score `-0.0951854`. The factors scale every good score by one common factor, so they do not move this optimum.
- A saved run holds `performance_score.png`: the border of good designs at height zero, the score cloud, and the best sampled score.
  Last, it writes `Results.json` with the settings and the best sampled design (not the per-row arrays) and prints `Results: <path>`.
- The best sampled design has the largest normalized margins of the sample. It is neither robust to an uncertainty model nor a global optimum.

`crash_point_optimization.run()` optimizes one design twice from the bad start `[555000, 355000] N` (`F1 > F2` violates the force order).

- The quantity search (`optimize_quantities_of_interest`) minimizes the peak acceleration subject to `E_rem <= 0` and `F1 - F2 <= 0`.
  Its analytic optimum is `F1 = F2 = 405600 N` with `202.8 m/s²`.
- The score search (`optimize_performance_score`) minimizes the requirement score of the normalized deficits,
  with the factors `[5.3e3, 3.1392, 1.7e4]`. Its analytic optimum is `(405600, 553760) N` with the score `-9.51854`.
- `check_candidate` checks each returned design independently of the solver: it must be finite and inside the design space,
  and a new evaluation must meet every requirement within `constraint_tolerance=1e-6`.
  `valid` needs all three tests; `converged` is the solver result property (`CONVERGED` or `OPTIMAL`); `useful_completion` needs both.
- Solver settings: both searches use SLSQP through `"scipy-minimize"` with `BASE_SOLVER_OPTIONS`,
  the objective tolerance `ftol=1e-12` and the absolute finite-difference step `eps=1.0` N.
  The SLSQP defaults (`ftol=1e-6`, a step of 1.49e-8 N) stop too early on forces of about 5e5 N:
  in a measurement, the quantity search then stopped at about `[455000, 455000] N`, and the score search at the bad start.
  Tradeoff: these settings suit forces of 1e5 to 1e6 N; other bounds can need other steps.
- `max_iterations` adds an iteration limit to `BASE_SOLVER_OPTIONS`. With another solver or explicit `solver_options`, it raises `ValueError`,
  because the solver options records have no common iteration field.
- A saved run holds `crash_candidates.png`: score contours over a `landscape_resolution x landscape_resolution` grid (default 101),
  blue below zero (good designs) and purple above (bad designs), the border of good designs, the start, and both candidates.
  The landscape is evaluated only when the figure is drawn.
  Last, the run writes `Results.json` with the settings and both candidate checks and prints `Results: <path>`.
  An options record has no JSON form, so `base_solver_options` records whether the default solver ran with `BASE_SOLVER_OPTIONS`
  (true also with `max_iterations`, which the file records apart).
- Try `run(max_iterations=10)` (a budget stop: no useful completion),
  `run(normalization_factors=(5.3e5, 313.92, 1.7e6))` (the score search converges at the bad start, and its candidate is not valid),
  and `run(solver="pattern-search")` (the quantity candidate converges far from the optimum, a local stop).
- A convergence signal alone does not show that a candidate is good; the independent check does.

## Drone model and seed search

The no-load speed `Kv * battery_voltage / 60` revolutions per second caps the propeller speed of `quadrotor_uav_model`.
At that speed the motor back electromotive force (back-EMF) equals the supply voltage, so no torque remains.
The model uses the smaller of this bound and the torque-limited speed, and `speed_diagnostics` reports both.
The keyword `battery_voltage` (default 24 V) sets the bound and the battery energy.

`uav_seed_search.py` finds a seed: a starting design that meets every requirement of one product.

- `uav_problem()` holds the bounds, payloads, requirement limits, and stored starting designs of five products.
- `uav_seed_search` checks each start, repairs only a start that fails, and checks the repaired design again.
- The repair minimizes the largest requirement deficit with SciPy Sequential Least Squares Programming (SLSQP).
  This is the phase I feasibility problem of constrained optimization.
- The default limit of 60 iterations sets the work. `repair_seed(maximum_evaluations=N)` also caps the objective and constraint callback rows of the repair
  (`EvaluationBudget` of the point solvers); an exhausted cap stops the repair with the status `MAX_EVALUATIONS`, and the independent check still decides.
- On the five stored starts, the repair used 755 to 1017 model evaluations and qualified every start.
  The repair keeps the deficits of the last `d + 2` rows, so the difference step in the margin `s` reuses the unchanged design instead of a new model call.
- Only the independent check qualifies a design. The solver status never does.
- `uav_problem()` also holds the production volumes, the economies-of-scale exponent `-0.01`, and the complexity cost 3,500,000 per distinct component design.
- The racer needs at least 60 m/s and the surveyor at least 50 min of hover time.
  With the rotor-speed cap, a faster racer (75 m/s) and a longer surveyor hover time (90 min) left their frame regions too small to share a frame with the other products.
  The racer stays the fastest product and the surveyor the longest-flying product.

## Drone product family

`uav_product_family.py` designs a family of the five drone products.
A product family is a set of products that can share component designs.
Sharing raises the demand of one design, which lowers its unit cost, and each distinct design adds a complexity cost.
`run()` runs seven steps and returns a `UavFamilyResult`:

1. Seeds: it checks the stored design of each product and repairs a design that fails (`uav_seed_search`).
   A seed that does not qualify raises `UavFamilyError` before any search.
2. Solution spaces: it grows a box solution space and a component solution space around each seed (`optimize_box`, `optimize_components` with `PlanarRegion`).
3. Family design: for each component, it searches which products share one design.
   In the box spaces, the interval intersections are exact.
   In the component spaces, `validate_component_commonality` finds the feasible, failed, and unresolved commonality patterns.
   A linear-program test of the region planes and the catalogue hull facets decides a pattern that the local search leaves open.
   Each assignment of feasible patterns then gets a cost search.
4. Compensation (`use_compensation=True`, off by default): the A-space holds the motor, frame, electronic speed controller (ESC), and battery coordinates, the early-decision variables.
   The B-space holds the propeller coordinates, the late-decision (compensation) variables.
   The study grows solution-compensation spaces, searches the shared family, and then the propeller family.
5. Commonality heuristic: `clique_compatible_groups` estimates the fewest designs of each component.
6. Metaheuristic: the genetic algorithm family search runs five times per component; the report summarizes the runs and compares them with step 3.
7. Independent designs: each product is optimized alone by pattern search from several valid starts: the seed, the stored design, and its designs in the families of steps 3, 4, and 6.
   The cheapest valid result is the cost reference, so it never costs more than any valid start.

Then `cost_summary` prints the family cost of each search against the independent designs, and the figures are drawn, saved, and shown (`uav_product_family_figures.py`).
A negative relative difference is a saving.
A component without a finite family cost leaves the total unavailable instead of inventing a number.

Cost searches:

- Each assignment cost search (steps 3, 4, and 6) runs pattern search, then refines the design with SLSQP on a tightened problem (`hybrid_family_optimizer`).
  The tightened problem moves every region score and hull deficit inward by the back-off `constraint_backoff` (default `1e-4`) and each bound by the back-off times its width.
  A refined design therefore passes the exact check of the original problem, also on a region boundary.
  The function returns the cheaper of the two phase designs that pass that check.
  Tradeoff: the refined design lies inside the boundary by about its back-offs, so it can cost slightly more than a design on the boundary.
  The box searches use no back-off.
- The commonality checks use a local SLSQP score search (`budgeted_score_search`) with two limits: `commonality_max_iterations` iterations (default 100)
  and `commonality_maximum_evaluations` callback rows (default 3000). The search runs through the point adapter `scipy_minimize`, so it follows the
  path of a direct SLSQP call and only the allowance is new. An exhausted allowance stops the search; the independent check still decides.
- The commonality search is deterministic, so steps 3 and 5 share one memoizing finder per component (`memoized_common_design`).
  Step 5 then searches only the subsets that step 3 did not search; its covers, witnesses, and counters do not change, but its time counts only those searches.
  In a small run, step 5 took 0.02 s instead of 5.6 s.
- `share_metaheuristic_answers=True` (default off) lets the genetic runs of one component in step 6 share such a finder and their solved assignments
  (`optimize_component_product_family_metaheuristic_runs` with `share_solved_assignments=True`).
  Their assignments and costs do not change, but the run times and work counters of the later runs then no longer describe independent runs.
  With three runs per component in a small run, step 6 made 94 commonality searches instead of 245.
  With five runs per component (population 5, 20 generations, 50 evaluations per cost search) on regions of 10 iterations with 100 samples,
  step 6 with the shared finder alone made 631 assignment evaluations in about 37 s; with the shared solved assignments too, 226 in about 14 s.
- `separable_group_searches=True` (default off) searches each group of steps 3 and 4 once and assembles every assignment from these group designs (`separable_box_family`, `separable_group_starts`).
  The family cost is a sum of group costs, and the bounds, regions, and hull act on each group alone, so the cheapest design of a group does not depend on the other groups (memoization over groups).
  Each assembled design still gets the family check. A group search has the width of one component, 2 or 3 coordinates, instead of up to 15.
  Tradeoff: both searches are local, so designs and costs can differ from the joint search, mostly at the level of the search tolerances; a nonconvex group can end in another local minimum.
  The genetic runs of step 6 keep the joint search, because the library optimizer does not receive the assignment.
  On regions of 10 iterations with 100 samples (11 component assignments), the component cost searches of step 3 took about 22 s instead of 47 s, with equal or lower costs.
- Six evaluation allowances bound the searches. The iteration limits apply as well. An exhausted allowance stops that search;
  it proves neither that no qualified design exists nor that a result is optimal, and the independent check of each design still decides.

  | Search | Field | Default | Unit |
  | --- | --- | --- | --- |
  | Phase I seed repair, steps 1 and 4 | `seed_repair_maximum_evaluations` | `None` (iteration limit 60 alone) | objective and constraint callback rows of the point accounting boundary (`EvaluationBudget`) |
  | Commonality score search, steps 3 to 6 | `commonality_maximum_evaluations` | 3000 | score-objective and inequality callback rows of the SLSQP score search |
  | B-space (propeller) search of step 4 | `compensation_maximum_evaluations` | 3000 | calls of `evaluate_b_space` in one B-space search (one call per distinct design); a call can reuse a stored evaluation, so base-model evaluations are at most this count |
  | Assignment cost search, steps 3, 4, and 6 | `family_maximum_evaluations` | `None` | pattern-search evaluations |
  | Full-design recovery of step 4 | `recovery_maximum_evaluations` | 1000 | pattern-search evaluations |
  | Independent-design search of step 7 | `individual_maximum_evaluations` | 100000 | pattern-search evaluations |

  `None` leaves the other limits of that search as the only bound: the iteration limit of the seed repair, and the mesh and iteration limits of pattern search.
- `search_history_limit=None` (default) keeps every iteration record of each pattern search in the result: the poll designs, objectives, and violations.
  A positive value keeps only the latest records. Designs, costs, and evaluation counts do not change, and no step reads the history.
  In the component family of step 3 on regions of 10 iterations with 100 samples, a limit of 1 kept 11 of 1,047 records (3,327 of 252,890 floats).
- Every search is local and bounded, so the enumeration of the assignments does not prove a global optimum.

Defaults and run time:

- The default call runs the full study: 300 exploration and 300 consolidation iterations with 300 samples each, padding of 1,000 to 10,000 rows per component iteration, five metaheuristic runs, and random seed 4.
- The component searches of step 2 take most of the time; the metaheuristic study and the figures take a small part of it.
  The default run is very long; the [examples README](../README.md#relative-run-times) gives the measured ratio.
- In a default run with random seed 4, the former single random generator, and the former frame price constant 18.553, the box family cost 10.36 percent less and the component family 9.67 percent less than the independent designs.
  The corrected constant 18.855 moves each percentage by less than 0.007 percentage points.
  Every commonality pattern was decided (none unresolved), and every genetic algorithm run found a finite family.
  The per-product streams of step 2 and the per-run streams of step 6 (see below) change the seeded draws, so a new default run gives other percentages within sampling variation.
  The box family is the cheaper one here: the box frame regions of the cinematic product and the surveyor overlap, but their component frame regions do not.
  Each product grows its component regions in a separate search, so they need not contain its box regions.
- `run(FAST_FIRST_RUN)` runs every step with small budgets, records the run below `RESULTS`, and shows the summary figures.
  `uv run python examples/application_examples/uav_product_family.py --fast-first-run` does the same.
  Add `--no-save` and `--no-show`, or pass `results_folder=None` and `show_figures=False`, for a run with no file and no window.
  Its regions are small, so few products can share a design.
- `run(UavFamilyOptions(run_optimization=False))` only evaluates the stored designs.

Random streams and workers:

- Each product of step 2 draws from its own random stream, derived from `random_seed` and the product index (`unit_stream`).
  Each genetic algorithm run of step 6 draws from its own stream, derived from `random_seed`, the component, and the run; it does not depend on the number of runs.
  The seed and A-space searches of step 4 draw from one study stream of `random_seed` in step order.
- `workers` (default 1) sets the worker processes of step 2. With more workers, a process pool grows the solution spaces of the products at the same time.
  The streams do not depend on the order of the products, so the results do not depend on the worker count.
- With more workers, the progress block of a product prints when that product ends.
  The total work stays the same, and the search times include the contention of the other processes.
  In one measurement with 3 iterations of 40 samples per phase, five workers cut step 2 from about 15 s to about 8 s, including the start of the processes.
- The evaluators of `uav_variant_evaluator` can be pickled, so a worker process receives the evaluator of its product.

Figures:

- For each component, the summary figures show the solution spaces of all products and of each product, and the family cost against the number of component designs; with step 6, also the distribution of the runs.
- With a run folder, every figure is saved as a PNG file (200 dots per inch), a PDF file, and an editable figure file `<name>.pickle.gz` with the same name.
  `UavFigureOptions.formats` (default `("png", "pdf")`, values `"png"`, `"pdf"`, and `"svg"`) selects the image formats; the SSO convergence views use them too.
  Tradeoff: the default writes twice the image files of PNG alone and spends more time saving them.
  The formats select the image files only: `formats=("png",)` still writes the editable figure file beside each PNG file, so two files per figure.
  `UavFigureOptions.pickle_file=False` (default `True`) leaves the editable figure file out; with `formats=("png",)`, each figure is then one PNG file.
  After the run folder closes, `show_figures=True` (the default) shows them, and `run()` returns when you close the windows.
- `keep_figures=True` keeps the summary figures open after `run()` returns, also when they are saved, and returns them in `result.figures`.
  With `show_figures=True`, the windows open without waiting. With `show_figures=False`, call `matplotlib.pyplot.show()` to display them.
- `UavFamilyOptions.case_figures` (default `True`) adds the case figures: one figure per assignment of each family search,
  the convergence figures of every SSO search (with step 4 also of the A-space searches of the compensation study), and with step 4 the evaluation count of each product.
  They number in the hundreds, so they are drawn only with a run folder. Each one is saved and closed at once; it is never shown or kept.
  `draw_family_figures` takes the two groups as separate switches, `assignment_figures` and `search_metric_figures`.
- The run draws figures only when `UavFamilyOptions.create_figures` (default `True`) holds and the run saves, shows, or keeps them.
  `create_figures=False` draws no figure, also with a run folder. Without a run folder it also skips the region reconstruction of the figures;
  with one, the reconstruction still runs once for the figure data of `Results.json`, so the run can be drawn later. The preview with `run_optimization=False` draws no figure.
- `UavFamilyOptions.figures` holds the display settings, a `UavFigureOptions` record:
    - `figure_size=None` (default) keeps the default sizes. `figure_size=(W, H)` sets the cost figure to `W` by `H` inches and scales every other figure in proportion:
      each width by `W / 6.4` and each height by `H / 3.955`. The defaults are 12.6 by 8.0 inches (solution spaces of a two-coordinate component),
      8.4 by 14.6 (three coordinates), 6.4 by 3.955 (cost, a golden landscape), 4.8 by 4.8 (one assignment of three coordinates, a square; 6.4 by 5.0 for two), 4.0 inches per panel by 2.472 (run distributions, golden landscape panels),
      and 6.4 by 3.955 (evaluation counts). The text scales with the figures: its base size is `12 * min(W / 6.4, H / 3.955)` points, so `(3.2, 2.2)` gives 6-point text.
      Matplotlib leaves the axis labels of 3-D axes out of the figure layout, so at a fixed text size they would reach the legend or the next tile of a reduced figure.
      Markers and line widths keep their point sizes. The SSO convergence views keep their own sizes.
    - `metaheuristic_median=False` removes the dashed median lines of the run distributions, and `metaheuristic_runtime=False` removes their runtime panel.
    - `cost_parameters_in_title=False` replaces the cost title `motor: e = -0.01, complexity cost 3.5e+06` by `motor: cost against the number of designs`.
- Colors follow the color roles of the shared figure style: green and red mean only good and bad designs, so these figures use neither.
  Each product, and each group of an assignment figure, has one color: blue, cyan, yellow, purple, then dark grey.
  The kinds of space differ by line style: dashed for the box solution space, solid for the component solution space, and dotted for the compensation space.
  Their legend keys, the reference lines, and the independent designs are dark grey; the catalogue hull is black.
- An assignment figure draws each product in the color of its group, and its legend names the members of each group.
  A 3-D assignment figure shows the legend below the axes, so it covers neither the view nor the tick labels.
  The title gives the one-based group of each product, for example `motor, Component: groups [1, 2, 1, 3, 4]; cost 1.663e+08`.
  The optimized design of a group is drawn only for a finite cost and a finite, complete design.
- The assignment-count panel of the run distributions has one unit bin per integer count.
  The evaluation-count figure marks the end of the exploration phase only when consolidation iterations follow.

Saved results, checkpoints, and redraw:

- With a run folder, the study writes `Results.json` (the run-results envelope of `designoptpy.core.io`, run name `uav_product_family`).
  Its `settings` are the effective `UavFamilyOptions`; the catalogue folder is written as `"bundled"` or `"custom"`, never as a path.
  Its `results` hold `status` (`"model-preview"` or `"complete"`), the product names, and the two `5 x 5` response matrices of the stored designs;
  a complete run adds the qualified seeds, `step_seconds`, the `cost_summary`, and `figure_data`.
- The preview writes `Results.json` at its end. A complete run writes it after the cost summary, before the figures, so a figure failure cannot lose the data of a redraw,
  and, when it draws figures, again after them with `step_seconds["figures"]` and the final run time (an atomic replace). A run with `create_figures=False` writes it once, still with `figure_data`.
- After the solution spaces of each product, the study writes `checkpoint-product-<p>.json` (`<p>` one-based): the seeds, the box space, the five component regions as polytopes,
  the two run times, and the run histories of the two searches. Each checkpoint holds its own product, so a failed later product keeps the finished ones.
  With `--workers`, the checkpoints are written in completion order; the file set and the numbers do not depend on the worker count.
- `figure_data` (`uav_product_family_results.UavFigureData`) holds every value that a figure draws: the regions as polytopes (vertices and faces),
  the box spaces, the catalogue hull, every family assignment with its cost, design, and group bounds, the metaheuristic summaries, and the run histories of the SSO searches as plain series.
  Live objects such as regions, evaluators, and solver records have no file form, so a saved region draws but is no classifier, and no run resumes from the files.
- `redraw_figures("RESULTS/uav_product_family/<timestamp>/Results.json")` draws the figures of that run again into a new run folder, without any search:
  the same summary and case figure files as the run. It reads the file before it creates a folder, so a preview, an unfinished run, or a malformed file raises `ValueError` and creates nothing.
  `results_folder=None` shows the figures without files, and `options` sets the display settings of the redraw (the saved settings are informative only).
  `python uav_product_family.py --redraw RESULTS_FILE` does the same; `--redraw` with a study option (`--fast-first-run` or `--workers`) is an error, and `--no-save` and `--no-show` apply.
  A file that DesignOptRs writes has the same keys, so it redraws too.
- The run histories dominate the file. A tiny run with step 4 (one iteration per phase) wrote 0.8 MB, of which the run histories were about 72 kB.
  Scaled to the 600 iterations of a default search, this gives an estimate of about 21 MiB, below the 50 MiB limit of the reader (`InputLimits().maximum_file_bytes`).
  `read_uav_figure_data` and `redraw_figures` take `input_limits` for a larger file.
- Tradeoff: the files need the run histories and the region geometry of every search, also for a checkpoint.
  On 2026-11-26, with parallel work loading the computer, the saved fast first run took 160 s and 164 s, against 145 s for the study before this change in the same session
  (its other run, 552 s, met a heavier load), about 10 percent more.
  `results_folder=None` writes no file and skips this work.

## Drone catalogues

The default catalogues are snapshots, saved copies of data, stored in
[data/quadrotor_catalogues](data/quadrotor_catalogues/README.md).
Keep this data directory beside the example when copying its source.
The model resolves it relative to its own file.
Each component has one comma-separated file of hull facets; the catalogue README describes the [file format](data/quadrotor_catalogues/README.md#file-format).
Python runtime distributions exclude these source-example inputs.

The catalogue README states the [source and license](data/quadrotor_catalogues/README.md#source-and-license) of the data.
The data is licensed under the MIT OR Apache-2.0 license, as the example code is.

The catalogue hulls are the convex hulls of the supplier rows.

Use `feasibility_data_folder` to select another compatible catalogue directory.

- Each evaluation checks the status of the catalogue files and reads a file only when it is new or changed.
- The model keeps the facets of the files that it read, keyed by path, file identity, size, and modification time.
  An edited or replaced file changes that key, so it takes effect at the next evaluation.
- The file check is the larger part of the cost of a one-row evaluation.
  A caller can therefore load the facets once with `component_hull_facets` and pass them as `hulls` (the model functions and `uav_variant_evaluator`) or `hull` (`component_physical_feasibility`).
  The seed search, the product-family study, and its hull constraints load the facets once at their start, so they do not detect a catalogue file that changes during their run.
  With preloaded facets, a one-row model evaluation took about 1.3 ms instead of 2.0 ms, and a one-row hull score about 0.14 ms instead of 0.38 ms.
- Each catalogue stores a convex hull, the smallest convex region that encloses the component-property points of the catalogue.
- Read the [catalogue-hull limitation](data/quadrotor_catalogues/README.md) when you interpret physical feasibility scores.
  Hull membership does not establish commercial availability.
