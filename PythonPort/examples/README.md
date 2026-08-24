# Python examples

The examples use sample-major NumPy arrays and the public `designopt` family. They
are ordinary Python modules, so each
problem can be imported by tests or run directly.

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
- `point_optimization.py` compares local and population optimizers through the
  common `OptimizationResult` contract, then demonstrates retained
  pattern-search/SLSQP phases and a reproducible mixed-integer GA.
- `product_family_design.py` runs the native assignment GA and continuous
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
