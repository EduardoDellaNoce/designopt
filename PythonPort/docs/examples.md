# Examples

The `examples/` workspace member contains runnable, headless
scripts and integration tests. The tutorial sequence (see
[the tutorial guide](https://github.com/EduardoDellaNoce/designopt/blob/main/PythonPort/examples/tutorials/README.md) for learning objectives and prerequisites per
tutorial) covers:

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
spaces, point-optimizer comparisons, truss analysis, and a Box X-Ray session.
See [the example sources](https://github.com/EduardoDellaNoce/designopt/tree/main/PythonPort/examples) for what each script demonstrates.

From the workspace root, run any script with `uv run python`, for example:

```shell
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/truss_analysis.py
```

## Producing a figure

`examples/xray_session.py`, run directly (`uv run python
examples/xray_session.py`), evaluates the committed
`XRayInputCarCrash.xlsx` Box X-Ray workbook and saves the combined
projections figure plus one 300 dpi PNG per projection axes under
`RESULTS/XRay/`. Imported as a module (`from xray_session import run`), the
same walkthrough stays headless by default; pass `save_directory=` to write
the same figures without opening a window. See [Box X-Ray](xray.md) for the
underlying session and export API.
