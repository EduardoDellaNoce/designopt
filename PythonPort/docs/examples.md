# Examples

DesignOpt can find one best design or a region of designs that meet your
requirements. The examples explain those ideas through mathematics and
physical systems, with a separate tutorial path for learning the API.

| Collection | What it is for | First example |
| --- | --- | --- |
| [Tutorials](https://github.com/EduardoDellaNoce/designopt/blob/main/PythonPort/examples/tutorials/README.md) | Guided lessons: mappings, solution spaces, surrogates, multifidelity, compensation, point optimization, batch analysis, requirement spaces, and component spaces. | Tutorial 01: predict outputs from design choices. |
| [Simple examples](https://github.com/EduardoDellaNoce/designopt/blob/main/PythonPort/examples/simple_examples/README.md) | Abstract problems: spheres, ellipses, analytical minima, synthetic data, component-sharing intervals, and benchmark studies. | Find a box of acceptable points inside a sphere. |
| [Application examples](https://github.com/EduardoDellaNoce/designopt/blob/main/PythonPort/examples/application_examples/README.md) | Physical problems: trusses, bead descent, car crashes, and drones. | Compute displacement and stress in a loaded truss. |

Start with tutorials 01–02 if you are new to the toolbox. The distinction
between simple and application examples is the problem's physical meaning,
not its difficulty. See the [example navigation guide](https://github.com/EduardoDellaNoce/designopt/blob/main/PythonPort/examples/README.md)
for setup, expected output, imports, and a suggested reading path.

From `PythonPort`, after installing the workspace environment:

```shell
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/application_examples/truss_analysis.py
```

The examples use public package APIs. Their `tests/` directory
contains development checks rather than learning material.

## Producing a figure

`examples/application_examples/xray_session.py`, run directly (`uv run python
examples/application_examples/xray_session.py`), evaluates the committed
`XRayInputCarCrash.xlsx` Box X-Ray workbook and saves the combined
projections figure plus one 300 dpi PNG per projection axes under
`RESULTS/XRay/` and opens the interactive interface with a GUI-capable
backend. Imported as a module (`from examples.application_examples.xray_session import run`), the
same walkthrough stays headless by default; pass `save_directory=` to write
the same figures without opening a window. See [Box X-Ray](xray.md) for the
underlying session and export API.
