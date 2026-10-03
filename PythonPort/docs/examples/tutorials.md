# Tutorial path

From the Python source checkout, install the workspace as described in
[installation](../releasing.md#installation-and-registry-status). Each module under
`examples/tutorials/` has a `run()` function returning a result and can also be
executed directly. Read its docstring for controls and returned evidence.
Stochastic examples use random sampling. Each creates its own NumPy generator and controls its reproducible random state.

## First mapping

Each row represents one design.
Each column represents one variable. Tutorial 01 maps three
dimensionless designs to distance from `[1, 1, 1]`. Its three outputs are
`sqrt(3)`, zero, and one.
The response axis has length one, called a singleton dimension.
Evaluators expect `(n_samples, n_measures)`, even with only one measure.
A shared target is passed with `parameter_mode="single"`.
NumPy expands that target's implicit length-one row axis across the designs; this is broadcasting.
Array operations process the complete batch together, called vectorization.

<!-- example-source: tutorials/tutorial_01_system_mapping.py -->

## First region

Tutorial 02 asks for all sampled designs whose squared radius is at most one.
It starts from the feasible origin, searches within a bounded square with an
explicit seed, and divides its maximum iteration count between exploration and
consolidation. Inspect `candidate_box`, termination evidence and the sampled
trace. A returned box is empirical evidence; independent validation is needed
before claiming that its interior satisfies the requirement.

<!-- example-source: tutorials/tutorial_02_box_solution_space.py -->

## Choose a bounded workflow

Choose point optimization when you need one design minimizing an objective.
Choose solution-space optimization when you need a region meeting inclusive
performance limits. The following recipes demonstrate both choices using
dimensionless variables. For a physical model, state the coordinate, force,
mass and response units before defining limits.

`run_point()` uses inequalities `c(x) <= 0`, finite bounds, and separate hard callback-row caps.
A callback is a supplied model function. A callback-row cap limits how many design rows that function may evaluate.
It allows 40 Sequential Least Squares Programming (SLSQP) iterations.
It rejects failed termination or independently detected final infeasibility.
It also checks the analytic constrained optimum. `run_region()` uses 100 rows per iteration and
a fixed seed, then a separate seed for validation. Its `purity` is a sampled
fraction, not a proof of robust feasibility. The validation budget is separate
from the search budget. For export without a display, pass `figure_path="region.png"` under `MPLBACKEND=Agg`.
The recipe creates its own figure and clears it on every outcome.
Agg renders images without a display; it is a noninteractive Matplotlib plotting backend.

`run_budget_limited_point()` deliberately allows only one pattern-search
objective row. It retains a feasible incumbent, the best verified feasible design so far, and exposes `budget_exhausted`,
`converged`, `success`, and actual counts.
This outcome does not establish an optimum. Global callback-row caps and native solver limits are separate controls;
see [point budgets](../point-optimization.md) before changing them.

<!-- example-source: tutorials/starting_recipes.py -->

| Lesson | Source module under `examples/tutorials/` | Observable result |
| --- | --- | --- |
| 01 Mapping | `tutorial_01_system_mapping.py` | Sample-major responses from design choices. |
| 02 Box spaces | `tutorial_02_box_solution_space.py` | A grown and trimmed region with optimization history. |
| 03 Surrogates | `tutorial_03_surrogate_model.py` | Predictions and regression errors on independent designs. |
| 04 Multi-fidelity | `tutorial_04_multi_fidelity.py` | Low/high-fidelity decisions and corrected evaluation. |
| 05 Compensation | `tutorial_05_compensation.py` | Feasibility after optimizing compensating variables. |
| 06 Point optimization | `tutorial_06_point_optimization.py` | A local optimum and its retained iteration trace. |
| 07 Batch analysis | `tutorial_07_batch_analysis.py` | Comparable results for option variants. |
| 08 Requirement spaces | `tutorial_08_requirement_spaces.py` | Labels under each performance/feasibility convention. |
| 09 Components | `tutorial_09_component_solution_space.py` | Candidate regions mapped by an explicit component layout. |

```shell
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/tutorials/tutorial_02_box_solution_space.py
```

Read 01 first, then 02 for region optimization. Choose 03–05 for cheaper or
compensated evaluation, 06 for one best design, 07 for option studies, 08 for
label conventions, and 09 for modular regions. Continue with
[mathematical examples](simple.md) or [physical applications](applications.md).

[All examples](../examples.md) · [Execution contracts](../contracts.md)

## If the first run fails

[Task-first troubleshooting](../troubleshooting.md) covers setup, shapes,
physical inputs, budget outcomes and figure export.

- An import failure usually means the source environment or component is
  missing. Follow [source installation](../releasing.md#installation-and-registry-status)
  and run from `PythonPort`.
  These examples are development assets.
- Shape diagnostics name the boundary: keep design and measure matrices
  sample-major and retain singleton response columns.
- A budget or unsuccessful termination needs inspection of status, counts,
  feasibility and the last verified incumbent before increasing work.
- A figure export needs a writable destination. Set `MPLBACKEND=Agg` before
  starting Python on a machine without a display.
  Do not change the global backend after importing plotting libraries.
