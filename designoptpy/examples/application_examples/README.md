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
  The continuous-area study is the longest default run; [its section](#continuous-area-stiffness) gives a fast first run.
- Direct execution of a script records the run in a new `RESULTS/<module>/<timestamp>/` folder below the current folder.
  The X-Ray scripts instead save their exports in a new folder below `RESULTS/XRay` or `RESULTS/XRayStoredData`.
- An imported `run()` writes no files by default. `results_folder="RESULTS"` keeps a timestamped run folder and console log.
- Run folders contain outputs and input data, including the X-Ray workbook, without source copies.
- The X-Ray run also writes its exports there unless `save_directory` selects another location.
- A debugger breakpoint in a run function lets you inspect each algorithm step.

| Example | Physical problem | What to expect |
| --- | --- | --- |
| [truss_analysis.py](truss_analysis.py) | Calculate displacement and stress in a triangular three-bar structure under a downward load. | Prints nodal displacements, bar stresses, and bar forces beside hand statics, and counts the sampled tube designs that meet the strength limits. `run()` also returns reactions and strains. Start with this application. |
| [continuous_area_stiffness.py](continuous_area_stiffness.py) | Calculate the axial stiffness of two parallel bars whose cross-sectional area varies along each bar. | Searches box, planar-trimming, and corner-removal solution spaces for a stiffness within 10 percent of the initial design, checks each region with 1,000 independent validation draws, and prints the search time, normalized measure, termination reason, and validation purity of each region. |
| [engineering_applications.py](engineering_applications.py) | Calculate gravity-driven bead motion and crash-energy absorption by two deforming structures. | Solves the bead's fastest-descent curve and prints analytical and numerical travel times. Import `car_crash_2d` or `car_crash_5d` to evaluate crash energy, peak acceleration, and deformation order. Import `car_crash_good_geometry` for the analytic region of good designs and its largest box. |
| [xray_session.py](xray_session.py) | Classify crash designs by forces, vehicle mass, and deformation distances. | Evaluates two-variable projections of the five-variable design space. Direct execution saves images and data using the adjacent workbook. |
| [xray_stored_data.py](xray_stored_data.py) | Explore crash designs from an existing campaign of model results. | Evaluates the crash model once, then filters and relabels its stored rows without further model calls. |
| [quadrotor_uav.py](quadrotor_uav.py) | Calculate payload-carrying drone performance and catalogue compatibility. | Prints performance and physical feasibility responses for a reference design using adjacent catalogue snapshots. |
| [uav_seed_search.py](uav_seed_search.py) | Find a starting design (seed) that meets every requirement of a drone product. | Checks the stored starting design of five drone products, repairs the ones that fail, and prints whether each one qualifies. |

From `designoptpy`, after [environment setup](../../README.md#installation-and-availability):

```shell
uv run python examples/application_examples/truss_analysis.py
uv run python examples/application_examples/continuous_area_stiffness.py
uv run python examples/application_examples/engineering_applications.py
uv run python examples/application_examples/xray_session.py
uv run python examples/application_examples/xray_stored_data.py
uv run python examples/application_examples/quadrotor_uav.py
uv run python examples/application_examples/uav_seed_search.py
```

The truss, continuous-area, and bead-slide examples need no external data.
Read tutorial 01 for design-to-response mapping.
Read tutorial 02 before searching for acceptable regions.
Each model function documents its input units and output columns.
Keep those units when modifying a design.

## Bead slide

- `engineering_applications.run()` returns the cycloid reference and its sampled-polyline travel time.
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

The default study of `run()`:

- Four area values per bar (eight design variables), 100 samples per iteration, and 40 iterations of each phase.
- 1,000 integration points per bar and 1,000 validation draws per region.
- After each method, `run()` prints the search time, the normalized measure, the termination reason, and the validation purity with its interval.
  `ContinuousAreaSearch.elapsed_seconds` stores the search time.
- Every search uses growth rate 0.02, fixed iteration counts, and no leanness step.
  The other trimming settings keep their library defaults.
- `run(**FAST_FIRST_RUN)` runs the former small study: one area value per bar, 32 samples, two iterations, 50 integration points, and 64 draws.
  With one value per bar, every method returns a box.
  `uv run python examples/application_examples/continuous_area_stiffness.py --fast-first-run` records this small study.

Validation in `run()`:

- `run()` checks each returned region with `designoptpy.sso.estimate_solution_space_purity`.
- The keyword `validation_samples` sets the independent draws per region. The default is 1,000, and `0` skips the check.
- Each method uses a new validation generator with the seed `(seed + 104729) % 2**32`.
- The result `validation` reports the empirical purity with a 95 percent Wilson interval.
  The empirical purity is the fraction of valid designs among the in-region draws.
  The box is checked with draws from the box; a component region is sampled one component at a time inside its region, so all its draws are evaluated.
- A finite sample estimates the purity. It does not prove that every design in the region is good.

## Car-crash workbook and figures

[data/XRayInputCarCrash.xlsx](data/XRayInputCarCrash.xlsx) configures the X-Ray
example's variables and requirements.
The script resolves this path relative to its own file, so another working directory does not change the input location.

Direct execution saves the combined projection figure and one Portable Network Graphics (PNG) image per projection at 300 dots per inch (dpi).
It also saves `results.csv` and `data.npz` under `RESULTS/XRay/`, relative to the current working directory.
With an interactive plotting backend, it opens the graphical user interface (GUI).
A backend is the plotting implementation that draws windows or image files.
To evaluate without a display or files, import the function from a Python session in `designoptpy`:

```python
from examples.application_examples.xray_session import run

result = run()  # Evaluate without writing files or opening a window.
```

Pass `save_directory="my-results"` to save the exported files.
Pass `show=True` to open the interactive interface.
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

stored = run(number_rows=2_000, rng=5)  # No display or files.
print(stored.sample_data.design_samples.shape)
stored.session.optimize(rng=5)
stored.session.evaluate_projections(rng=5)
```

Pass `results_folder="RESULTS"` to retain all source designs and responses in `stored_samples.npz`.
The file sits beside the copied workbook and console log.
The run folder also receives the figure and projection exports unless `save_directory` selects another parent.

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
- SLSQP has no evaluation limit, so the default limit of 60 iterations sets the work.
- On the five stored starts, the repair used 786 to 1079 model evaluations and qualified every start.
- Only the independent check qualifies a design. The solver status never does.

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
- Each catalogue stores a convex hull, the smallest convex region that encloses the component-property points of the catalogue.
- Read the [catalogue-hull limitation](data/quadrotor_catalogues/README.md) when you interpret physical feasibility scores.
  Hull membership does not establish commercial availability.
