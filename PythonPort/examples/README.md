# Learn DesignOpt through examples

DesignOpt selects design variables that meet requirements.
**Point optimization** searches for one best design.
**Solution Space Optimization (SSO)** searches for a region of acceptable designs.
For example, a truss model predicts displacement, and requirements limit the permitted displacement.
A sphere example teaches the same design-and-requirement workflow with a mathematical model.

## Choose a starting example

| Folder | Purpose | Start here |
| --- | --- | --- |
| [tutorials](tutorials/README.md) | Learn concepts and the application programming interface (API) in sequence. | [01: predict outputs from design choices](tutorials/tutorial_01_system_mapping.py), then [02: find acceptable regions](tutorials/tutorial_02_box_solution_space.py). |
| [simple_examples](simple_examples/README.md) | Apply a method to a mathematical problem that requires no engineering background. | [Find a box inside a sphere](simple_examples/solution_space_sphere.py). |
| [application_examples](application_examples/README.md) | Connect design variables and requirements to a physical system. | [Analyze a loaded truss](application_examples/truss_analysis.py), then examine car crashes or drones. |

Tutorials follow learning objectives.
The other folders group examples by the problem they describe.
Trusses and drones are physical applications.
Spheres, analytical functions, synthetic data, and abstract component-sharing intervals are mathematical examples.
Analytical functions provide formula-based results. Synthetic data are generated rather than measured from a physical system.
Some mathematical examples contain advanced studies that take longer to run.

## Run the first examples

Install Python 3.12–3.14 and `uv` as described in the
[workspace setup guide](../README.md#installation-and-availability).
From the repository root, run:

```shell
cd PythonPort
uv sync --locked --all-packages --group dev
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/application_examples/truss_analysis.py
```

The first script prints model outputs for a small set of designs.
The sphere script prints box bounds and the acceptable fraction of an independently sampled validation set.
The truss script prints displacement and stress arrays.
These three examples print terminal output and open no plot window.
Each folder guide describes the remaining scripts, required data, and figure options.

## Read and modify an example

1. Read the module description to understand its problem and assumptions.
2. Read the `run()` docstring, or the named study function, for inputs and outputs. A docstring is a function's help text. The final script block shows its call.
3. Change one input or requirement, then run the example again. NumPy design arrays contain one design per row and one variable per column.
4. Inspect the returned result for details beyond the printed summary.

You can also import examples from a Python session started in `PythonPort`:

```python
from examples.simple_examples.solution_space_sphere import run

box, validation_fraction = run()
print(box.lower, box.upper, validation_fraction)
```

Importing a module does not run its example.
The installed `designopt` packages contain the numerical methods.
These scripts demonstrate the public APIs.
For algorithm options, read [point optimization](../docs/point-optimization.md)
and the [documentation home](../docs/index.md).

## Source layout and verification

- The former flat scripts now reside in the two problem folders. Include the folder in commands and imports. The ellipse and distance models moved from `engineering_applications.py` to [simple_examples/geometric_models.py](simple_examples/geometric_models.py).
- [tests](tests/) verifies behavior. Full script checks run without a display in temporary directories through the dedicated examples lane, a separate check group. See [local verification](../README.md#local-verification).
- Application inputs reside under `application_examples/data`. Drone snapshots, saved copies of catalogue data, reside in its `quadrotor_catalogues` subdirectory. Keep that directory when copying source examples. Read the [provenance and redistribution-rights record](application_examples/data/quadrotor_catalogues/provenance.json). Runtime distributions exclude these source-example inputs.
- For long studies, select an output directory explicitly. Importing the library creates no result folders.
