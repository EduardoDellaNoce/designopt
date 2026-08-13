# DesignOpt Python tutorials

These tutorials
use Python composition, dataclasses, and explicit random generators.

1. `tutorial_01_system_mapping.py`: vectorized engineering model and callable mapping.
2. `tutorial_02_box_solution_space.py`: empirical box solution-space optimization.
3. `tutorial_03_surrogate_model.py`: polynomial and Gaussian-process surrogates.
4. `tutorial_04_multi_fidelity.py`: selective high-fidelity correction.
5. `tutorial_05_compensation.py`: compensation evaluator architecture.
6. `tutorial_06_point_optimization.py`: a single optimum and its trace.
7. `tutorial_07_batch_analysis.py`: reproducible option comparisons.
8. `tutorial_08_requirement_spaces.py`: Omega-0 through Omega-3 labels.
9. `tutorial_09_component_solution_space.py`: component layouts and candidate regions.

Every stochastic tutorial constructs a `numpy.random.Generator`; none modifies
NumPy's global random state.

