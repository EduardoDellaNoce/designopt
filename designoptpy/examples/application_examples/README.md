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
  The drone product-family study is the longest default run, then the continuous-area study; their sections ([drone](#drone-product-family), [continuous area](#continuous-area-stiffness)) give a fast first run.
- A script run and a plain `run()` call record the run in a new `RESULTS/<module>/<timestamp>/` folder below the current folder.
  The run first prints the path of this run folder.
- Run folders contain `Console Output.txt`, the figures, and input data, including the X-Ray workbook, without source copies.
  The X-Ray examples also write their `XRay-<timestamp>` export folder there.
- The continuous-area study and the drone product-family study then show their summary figures.
  The X-Ray examples open the X-Ray window. The run ends when you close the windows.
  The truss, bead-slide, drone-model, and seed-search examples draw no figure.
- `results_folder=None`, or the script option `--no-save`, writes no file.
- `show_figures=False`, or the script option `--no-show`, opens no window. Only the four scripts with figures or a window accept `--no-show`.
- `keep_figures=True` keeps the figures or the X-Ray window open after `run()` returns.
- The [examples README](../README.md#what-a-run-saves-and-shows) describes these options in full.
- A debugger breakpoint in a run function lets you inspect each algorithm step.

| Example | Physical problem | What to expect |
| --- | --- | --- |
| [truss_analysis.py](truss_analysis.py) | Calculate displacement and stress in a triangular three-bar structure under a downward load. | Prints nodal displacements, bar stresses, and bar forces beside hand statics, and counts the sampled tube designs that meet the strength limits. `run()` also returns reactions and strains. Start with this application. |
| [continuous_area_stiffness.py](continuous_area_stiffness.py) | Calculate the axial stiffness of two parallel bars whose cross-sectional area varies along each bar. | Runs a batch over division counts and sample counts. Each run searches box, planar-trimming, and corner-removal solution spaces for a stiffness within 10 percent of the initial design and checks each region with 1,000 independent validation draws. Prints each run with the normalized measure, termination reason, and validation purity of each method, then plots the measures, their tendency over the division counts, and sampled area distributions. It saves these figures and shows them when the study ends. |
| [engineering_applications.py](engineering_applications.py) | Calculate gravity-driven bead motion and crash-energy absorption by two deforming structures. | Solves the bead's fastest-descent curve and prints analytical and numerical travel times. Import `car_crash_2d` or `car_crash_5d` to evaluate crash energy, peak acceleration, and deformation order. Import `car_crash_good_geometry` for the analytic region of good designs and its largest box. |
| [xray_session.py](xray_session.py) | Classify crash designs by forces, vehicle mass, and deformation distances. | Evaluates two-variable projections of the five-variable design space with the adjacent workbook. A default run saves images and data in its run folder, then opens the X-Ray window and waits until you close it. |
| [xray_stored_data.py](xray_stored_data.py) | Explore crash designs from an existing campaign of model results. | Evaluates the crash model once, then filters and relabels its stored rows without further model calls. A default run saves the rows, images, and data, then opens the X-Ray window. |
| [quadrotor_uav.py](quadrotor_uav.py) | Calculate payload-carrying drone performance and catalogue compatibility. | Prints performance and physical feasibility responses for a reference design using adjacent catalogue snapshots. |
| [uav_seed_search.py](uav_seed_search.py) | Find a starting design (seed) that meets every requirement of a drone product. | Checks the stored starting design of five drone products, repairs the ones that fail, and prints whether each one qualifies. |
| [uav_product_family.py](uav_product_family.py) | Design a family of five drone products that share component designs. | Grows box and component solution spaces, searches which products share each component, compares the family cost with independent designs, and saves and shows the figures. The default run is very long; [its section](#drone-product-family) gives a fast first run. |

From `designoptpy`, after [environment setup](../../README.md#installation-and-availability):

```shell
uv run python examples/application_examples/truss_analysis.py
uv run python examples/application_examples/continuous_area_stiffness.py
uv run python examples/application_examples/engineering_applications.py
uv run python examples/application_examples/xray_session.py
uv run python examples/application_examples/xray_stored_data.py
uv run python examples/application_examples/quadrotor_uav.py
uv run python examples/application_examples/uav_seed_search.py
uv run python examples/application_examples/uav_product_family.py --fast-first-run
```

The truss, continuous-area, and bead-slide examples need no external data.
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
- The bead-time grid uses quadratic horizontal spacing, with the shortest segments near release.
- The segment time `2*length/(v0+v1)` is exact on each straight segment under constant gravity.
  Only the polyline geometry of the smooth curve is approximated.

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
- With a run folder, the figures are saved in PNG and PDF, and `Summary.csv` holds one row per method and run.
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

## Car-crash workbook and figures

[data/XRayInputCarCrash.xlsx](data/XRayInputCarCrash.xlsx) configures the X-Ray
example's variables and requirements.
The script resolves this path relative to its own file, so another working directory does not change the input location.

A default run, from the script or from a plain `run()` call, records a new `RESULTS/xray_session/<timestamp>` run folder below the current folder.
The run folder holds:

- `Console Output.txt`, a copy of the console output;
- a copy of the workbook;
- one `XRay-<timestamp>` export folder with the combined projection figure `projections.png`,
  one Portable Network Graphics (PNG) image per projection at 300 dots per inch (dpi), `results.csv`, and `data.npz`.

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
- The component searches of step 2 take about four fifths of the time, and the metaheuristic study about one eighth.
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
- With a run folder, every figure is saved as a PNG file (150 dots per inch) and a PDF file with the same name.
  `UavFigureOptions.formats` (default `("png", "pdf")`, values `"png"`, `"pdf"`, and `"svg"`) selects the formats; the SSO convergence views use them too.
  Tradeoff: the default writes about twice the figure files of PNG alone and spends more time saving them; `formats=("png",)` restores the former output.
  After the run folder closes, `show_figures=True` (the default) shows them, and `run()` returns when you close the windows.
- `keep_figures=True` keeps the summary figures open after `run()` returns, also when they are saved, and returns them in `result.figures`.
  With `show_figures=True`, the windows open without waiting. With `show_figures=False`, call `matplotlib.pyplot.show()` to display them.
- `UavFamilyOptions.case_figures` (default `True`) adds the case figures: one figure per assignment of each family search,
  the convergence figures of every SSO search (with step 4 also of the A-space searches of the compensation study), and with step 4 the evaluation count of each product.
  They number in the hundreds, so they are drawn only with a run folder. Each one is saved and closed at once; it is never shown or kept.
  `draw_family_figures` takes the two groups as separate switches, `assignment_figures` and `search_metric_figures`.
- The run draws figures only when `UavFamilyOptions.create_figures` (default `True`) holds and the run saves, shows, or keeps them.
  `create_figures=False` draws no figure, also with a run folder, and skips the region reconstruction of the figures. The preview with `run_optimization=False` draws no figure.
- `UavFamilyOptions.figures` holds the display settings, a `UavFigureOptions` record:
    - `figure_size=None` (default) keeps the default sizes. `figure_size=(W, H)` sets the cost figure to `W` by `H` inches and scales every other figure in proportion:
      each width by `W / 6.4` and each height by `H / 4.4`. The defaults are 12.6 by 8.0 inches (solution spaces of a two-coordinate component),
      8.4 by 14.6 (three coordinates), 6.4 by 4.4 (cost), 6.4 by 5.0 (one assignment), 4.0 inches per panel by 4.0 (run distributions), and 6.4 by 4.0 (evaluation counts).
      The text scales with the figures: its base size is `12 * min(W / 6.4, H / 4.4)` points, so `(3.2, 2.2)` gives 6-point text.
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

## Drone catalogues

The default catalogues are snapshots, saved copies of data, stored in
[data/quadrotor_catalogues](data/quadrotor_catalogues/README.md).
Keep this data directory beside the example when copying its source.
The model resolves it relative to its own file.
Each component has one comma-separated file of hull facets; the catalogue README describes the [file format](data/quadrotor_catalogues/README.md#file-format).
Python runtime distributions exclude these source-example inputs.

The catalogue README states the [source and license](data/quadrotor_catalogues/README.md#source-and-license) of the data.
The data is licensed under the MIT OR Apache-2.0 license, as the example code is.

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
