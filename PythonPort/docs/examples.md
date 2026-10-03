# Examples

DesignOpt can find one best design or a region of designs that meet your
requirements. The examples explain those ideas through mathematics and
physical systems, with separate tutorials for learning the application programming interface (API).

| Collection | What it is for | First example |
| --- | --- | --- |
| [Tutorials](examples/tutorials.md) | Guided lessons: mappings, solution spaces, surrogates, multifidelity, compensation, point optimization, batch analysis, requirement spaces, and component spaces. | Tutorial 01: predict outputs from design choices. |
| [Simple examples](examples/simple.md) | Abstract problems: spheres, ellipses, analytical minima, synthetic data, component-sharing intervals, and benchmark studies. | Find a box of acceptable points inside a sphere. |
| [Application examples](examples/applications.md) | Physical problems: trusses, bead descent, car crashes, and drones. | Compute displacement and stress in a loaded truss. |

If you are new to the toolbox, start with tutorials 01–02.
Simple examples explain abstract problems.
Application examples explain physical systems.
The categories describe the problem's physical meaning, rather than its difficulty. These collection guides are part of the built documentation.
Runnable modules live under `examples/` in the full Python source checkout;
they are development assets rather than installed package modules. Follow
[installation](releasing.md#installation-and-registry-status) before running them.

From `PythonPort`, after installing the workspace environment:

```shell
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/application_examples/truss_analysis.py
```

The examples use public package APIs. Their `tests/` directory
contains development checks rather than learning material.

## Producing a figure

Run `examples/application_examples/xray_session.py` directly with `uv run python examples/application_examples/xray_session.py`.
It evaluates the committed `XRayInputCarCrash.xlsx` Box X-Ray workbook.
It saves the combined projections figure and one Portable Network Graphics (PNG) image per projection axes under `RESULTS/XRay/`.
Each image uses 300 dots per inch (DPI).
With a graphical user interface (GUI) backend, it also opens the interactive interface.
A plotting backend is the implementation that renders figures or opens windows.
If imported with `from examples.application_examples.xray_session import run`, the walkthrough runs without a display by default.
Pass `save_directory=` to write the same figures without opening a window. See [Box X-Ray](xray.md) for the
underlying session and export API.
