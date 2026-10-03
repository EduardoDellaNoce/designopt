# Learn DesignOpt through examples

DesignOpt helps you choose design variables that meet requirements. You can
search for one best design (**point optimization**) or find a whole region of
acceptable designs (**solution-space optimization**). For example, a truss
model predicts how much a structure bends; requirements say how much bending
is acceptable. The same workflow can be learned with a simple sphere before
working with a physical model.

## Choose where to start

| Folder | Use it when you want to… | Start here |
| --- | --- | --- |
| [tutorials](tutorials/README.md) | Learn the concepts and API one step at a time. | [01: predict outputs from design choices](tutorials/tutorial_01_system_mapping.py), then [02: find acceptable regions](tutorials/tutorial_02_box_solution_space.py). |
| [simple_examples](simple_examples/README.md) | See a method on an abstract mathematical problem, without needing engineering knowledge. | [Find a box inside a sphere](simple_examples/solution_space_sphere.py). |
| [application_examples](application_examples/README.md) | Connect design variables and requirements to a physical system. | [Analyze a loaded truss](application_examples/truss_analysis.py), then explore car crashes or drones. |

Tutorials are organized by learning objective. The other two folders are
organized by the **problem's meaning**, not code length or difficulty:
trusses and drones are applications; spheres, analytical functions, synthetic
data, and abstract component-sharing intervals are simple examples. Some
simple examples contain advanced or longer-running benchmark studies.

## Run your first example

You need Python 3.12–3.14 and `uv`; see the
[workspace setup guide](../README.md#installation-and-availability).
From the repository root:

```shell
cd PythonPort
uv sync --locked --all-packages --group dev
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/application_examples/truss_analysis.py
```

The first script prints predicted outputs for a small set of designs. The
sphere example prints box bounds and the fraction of independently sampled
points that satisfy the requirement. The truss example prints displacement
and stress arrays. These examples print results to the terminal; they do not
open a plot window. Each folder guide explains the other scripts' outputs,
data needs, and figure options.

## Read and adapt an example

1. Read the module's opening description to understand the problem.
2. Find `run()` (or the named sweep function) and read its docstring for inputs
   and outputs. The block at the bottom shows how the script calls it.
3. Change one input or requirement and rerun. NumPy design arrays have one
   design per row and one variable per column.
4. Inspect the returned result when you need more than the printed summary.

From a Python session started in `PythonPort`, you can also import examples:

```python
from examples.simple_examples.solution_space_sphere import run

box, validation_fraction = run()
print(box.lower, box.upper, validation_fraction)
```

Imports do not run the examples. Numerical methods live in the installed
`designopt` packages; these scripts demonstrate their public APIs.
For algorithm options, see [point optimization](../docs/point-optimization.md)
and the [documentation home](../docs/index.md).

## Repository notes

- The former flat scripts now live in the two problem folders. Update old
  commands and imports to include the category. The ellipse and distance
  models formerly in `engineering_applications.py` now live in
  [simple_examples/geometric_models.py](simple_examples/geometric_models.py).
- [tests](tests/) contains verification code, not learning material. Full
  script checks run headlessly in temporary directories in the dedicated
  examples lane. See [local verification](../README.md#local-verification).
- Application data lives beside its examples under `application_examples/data`.
  Drone snapshots are in its adjacent `quadrotor_catalogues` directory. Preserve
  it when copying source examples and read its
  [provenance and redistribution-rights record](application_examples/data/quadrotor_catalogues/provenance.json).
  These are source-example inputs excluded from runtime distributions.
- Long studies should write outputs to a directory you choose. Importing the
  library does not create result folders.
