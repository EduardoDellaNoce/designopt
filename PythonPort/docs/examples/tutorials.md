# Tutorial path

From the Python source checkout, install the workspace as described in
[installation](../releasing.md#installation-and-registry-status). Each module under
`examples/tutorials/` has a `run()` function returning a result and can also be
executed directly. Read its docstring for controls and returned evidence.
Stochastic examples own a NumPy generator.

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
