# Python examples

The examples use sample-major NumPy arrays and the two public namespaces. They
are ordinary Python modules, so each
problem can be imported by tests or run directly.

- `benchmark_functions.py` contains vectorized analytical objectives used for
  optimizer and surrogate comparisons.
- `point_optimization.py` compares local and population optimizers through the
  common `OptimizationResult` contract.
- `solution_space_sphere.py` finds an empirical box solution space inside a
  sphere and demonstrates independent validation sampling.
- `truss_analysis.py` demonstrates the engineering truss model.

Long parameter studies should write outputs below a user-selected directory;
the library does not create result folders as an import side effect.

