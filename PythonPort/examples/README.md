# Python examples

From the repository root, enter `PythonPort`, install the locked environment,
and run a first example:

```powershell
cd PythonPort
uv sync --locked --all-packages --group dev
uv run python examples/point_optimization.py
uv run python examples/tutorials/tutorial_01_system_mapping.py
```

The examples use sample-major NumPy arrays and public `designopt` APIs. Each
module exposes callable functions as well as its documented script output.
See [point solver capabilities](../docs/point-optimization.md) and
[dependency setup](../README.md) for the numerical contracts and environment.

- Analytical objectives used by optimizer and surrogate comparisons live in
  the library at `designopt.point.benchmarks`, including the
  `BENCHMARK_REGISTRY` of bounds, desired-output limits, and A/B-space splits
  for every benchmark.
- `benchmarking_solution_compensation_spaces.py` sweeps two solution
  compensation-space evaluator configurations across a registry selection,
  at example
  scale.
- `benchmarking_surrogate.py` compares random-sampling vs. active-learning
  Gaussian-process surrogate convergence across a registry selection,
  at example scale.
- `data_to_model_to_solution_space.py` trains and cross-validates a surrogate
  from noisy data, finds a feasible seed, grows a box solution space, and
  independently validates it against the noise-free system.
- `engineering_applications.py` collects the deterministic bead-slide,
  2-D/5-D car-crash, ellipsoid, and hollow-sphere application models.
- `point_optimization.py` runs one local Rosenbrock optimization through the
  common `OptimizationResult` contract, then demonstrates retained
  pattern-search/SLSQP phases and a reproducible mixed-integer GA.
- `product_family_design.py` runs exhaustive discrete assignment search and continuous
  common-design optimization with reusable typed results.
- `quadrotor_uav.py` evaluates the quadrotor sizing/performance model
  and its physical-feasibility responses.
- `solution_space_sphere.py` finds an empirical box solution space inside a
  sphere and demonstrates independent validation sampling.
- `truss_analysis.py` demonstrates the engineering truss model.
- `visualize_benchmark_functions.py` computes per-benchmark summary
  statistics and draws the 1D function-curve, 2D surface, and 2D
  classification-projection plots for a
  registry selection.
- `xray_session.py` parses the committed `data/XRayInputCarCrash.xlsx`
  workbook and evaluates its Box X-Ray
  projections headlessly through `designopt.sso.xray.XRaySession`; pass
  `save_directory=` to also exercise the restored per-sample results table,
  per-axis images, and `data.npz` archive, or `show=True` to open the
  interactive `designopt.xray` GUI.

Long parameter studies should write outputs below a user-selected directory;
the library does not create result folders as an import side effect.

`visualize_benchmark_functions.py` prints statistics when run directly. Import
its plotting functions to create figures, then call `plot.figure.savefig(path)`
or display them in an interactive Python session. X-Ray's blank initial
solution bounds select the central half of each design range. The workbook's
NaN energy/order requirement bounds disable those requirements; the example
therefore demonstrates acceleration requirements.

The quadrotor example reads five catalogue files, `motor_facets.csv`, `frame_facets.csv`,
`esc_facets.csv`, `battery_facets.csv`, and `propeller_facets.csv`, from the
`data/quadrotor_catalogues` folder beside it. Keep that folder when copying the example files.
Pass `feasibility_data_folder` to use another compatible catalogue directory;
call `refresh_component_catalogues()` after editing files at the same path.

Compensation Monte Carlo runs construct fresh evaluator modes so cached solver
history does not leak between independent repetitions. Surrogate comparisons
use nested random prefixes and paired initial designs. A single seeded curve
is an illustration, not evidence of general algorithm superiority; repeat
across seeds and report uncertainty for a scientific comparison. Full script
smoke tests run in temporary working directories in the dedicated examples lane.
