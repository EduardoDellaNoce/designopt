# Python examples

The examples use sample-major NumPy arrays and the public `designopt` family. They
are ordinary Python modules, so each
problem can be imported by tests or run directly.

- Analytical objectives used by optimizer and surrogate comparisons live in
  the library at `designopt.point.benchmarks`.
- `data_to_model_to_solution_space.py` trains and cross-validates a surrogate
  from noisy data, finds a feasible seed, grows a box solution space, and
  independently validates it against the noise-free system.
- `point_optimization.py` compares local and population optimizers through the
  common `OptimizationResult` contract, then demonstrates retained
  pattern-search/SLSQP phases and a reproducible mixed-integer GA.
- `product_family_design.py` runs the native assignment GA and continuous
  common-design optimization with reusable typed results.
- `solution_space_sphere.py` finds an empirical box solution space inside a
  sphere and demonstrates independent validation sampling.
- `truss_analysis.py` demonstrates the engineering truss model.

Long parameter studies should write outputs below a user-selected directory;
the library does not create result folders as an import side effect.
