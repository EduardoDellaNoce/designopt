# Examples

The `examples/` workspace member contains runnable, headless
scripts and integration tests. The tutorial sequence covers:

1. system mappings;
2. box solution-space optimization;
3. surrogate models;
4. multifidelity evaluation;
5. compensation;
6. point optimization;
7. batch analysis;
8. requirement spaces; and
9. component solution-space optimization.

Additional scripts cover data-to-model-to-solution-space workflows,
engineering applications, product families, a quadrotor model, sphere solution
spaces, point-optimizer comparisons, and truss analysis.

From the workspace root, run any script with `uv run python`, for example:

```shell
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/truss_analysis.py
```
