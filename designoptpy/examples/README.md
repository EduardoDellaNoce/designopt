# Learn DesignOptPy through examples

DesignOptPy selects design variables that meet requirements.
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

- Trusses and drones are physical applications.
- Spheres, analytical functions, synthetic data, and abstract component-sharing intervals are mathematical examples.
  Analytical functions provide formula-based results.
  Synthetic data are generated, not measured from a physical system.
- Some mathematical examples contain advanced studies that take longer to run.

## Run the first examples

Install Python 3.12–3.14 and `uv` as described in the
[workspace setup guide](../README.md#installation-and-availability).
From the repository root, run:

```shell
cd designoptpy
uv sync --locked --all-packages --group dev
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/simple_examples/solution_space_sphere.py
uv run python examples/application_examples/truss_analysis.py
```

What the three scripts print:

- The first script prints model outputs for a small set of designs.
- The sphere script prints box bounds and the good fraction of an independently sampled validation set.
- The truss script prints displacements, stresses, and bar forces beside hand statics.
  It also counts the sampled tube designs that meet the strength limits.

These three examples print terminal output and open no plot window.
Each folder guide describes the remaining scripts, required data, and figure options.

## Read and modify an example

1. Read the module description to understand its problem and assumptions.
2. Read the `run()` docstring, or the named study function, for inputs and outputs.
   A docstring is the help text of a function. The final script block shows its call.
3. Change one input or requirement, then run the example again.
   NumPy design arrays contain one design per row and one variable per column.
4. Inspect the returned result for details beyond the printed summary.

You can also import examples from a Python session started in `designoptpy`:

```python
from examples.simple_examples.solution_space_sphere import run

box, validation = run()
print(box.lower, box.upper, validation.empirical_purity, validation.purity_interval)
```

Importing a module does not run its example.
The installed `designoptpy` packages contain the numerical methods.
These scripts demonstrate the public APIs. They are licensed under the MIT OR Apache-2.0 license.
For algorithm options, read the component guides listed in the
[workspace README](../README.md#solve-and-check-a-design).

The learning workflows accept `results_folder="RESULTS"` to record an optional run.

- A recorded run creates a new `<results_folder>/<workflow>/<timestamp>` folder and prints its path.
- `Console Output.txt` captures console output while the function runs.
  The archive restores the console streams when the function returns or raises an exception.
- The archive copies no source files.
- Lessons with optional figures save their default views in that folder when no figure destination is given.
- The return values do not change, so callers can inspect the numerical results directly.
- Individual model and plotting helpers have no run-recording side effects.

For example, configure a short box lesson explicitly:

```python
from designoptpy.sso import BoxSsoOptions
from examples.tutorials.tutorial_02_box_solution_space import run

result = run(
    options=BoxSsoOptions(
        number_samples=40,
        maximum_iterations=4,
        maximum_exploration_iterations=2,
        maximum_consolidation_iterations=2,
    ),
    rng=7,
    results_folder="RESULTS",
)
print(result.candidate_box)
```

Smaller search limits reduce work and can change solution quality.
The default problem constants stay fixed, so the analytical reference of each lesson remains valid.
To inspect individual steps, use breakpoints and the debugger.
Or import the function and inspect its result.

## If the first run fails

- **Import or setup failure.**
    - Run source examples from `designoptpy` after the [source installation](../README.md#installation-and-availability).
    - Example modules are development assets under `examples/`, not installed runtime modules.
    - If a required dependency is missing, repair the environment. Do not substitute an unrelated model.
- **Shape or real-value diagnostic.**
    - Keep design arrays `(n_samples, n_variables)` and response arrays `(n_samples, n_measures)`.
    - Keep a response column even for one measure.
    - The library rejects complex values before numeric conversion, including arrays with zero imaginary parts.
    - Read the named parameter in the diagnostic and check that input.
- **Budget exhausted or solver unsuccessful.**
    - Inspect `status`, `success`, `converged`, `budget_exhausted`, and the actual counts of a point result.
    - Evaluate final bounds and physical residuals independently. Inequality callbacks use `c(x) <= 0`.
    - An incumbent is the best design found so far.
      A feasible incumbent from a limited search does not establish an optimum.
    - For a solution space region, inspect the termination evidence and sample the returned region independently.
    - A validation fraction describes the tested samples.
      It does not guarantee that unsampled designs are good.
- **Physical model rejects a candidate.**
    - Keep coordinate, force, mass, and modulus units consistent with the requirements.
    - For tubes, sample radius and wall fraction. Then set `thickness = radius * wall_fraction` with `0 < wall_fraction <= 1`.
      Independent radius and thickness bounds can create invalid sections.
    - Use the returned measure names to align limits with output columns.
- **Headless figure export fails.**
    - Set `MPLBACKEND=Agg` before starting Python, and choose a writable destination.
      Agg is the Matplotlib plotting backend for image output without a display.
    - Do not change the global backend after importing plotting libraries.
    - Save returned figures with `figure.savefig(path)`. Close only figures that your code owns.

## Source layout and verification

- Scripts reside in the two problem folders. Include the folder in commands and imports.
  The ellipse and distance models are in [simple_examples/geometric_models.py](simple_examples/geometric_models.py).
- The [tests](tests/) folder verifies behavior.
  The `examples` Nox session, a separate check group, runs the full scripts without a display in temporary directories.
  See [local checks](../CONTRIBUTING.md#local-checks).
- Application inputs reside under `application_examples/data`.
    - Drone snapshots, saved copies of catalogue data, reside in its `quadrotor_catalogues` subdirectory.
    - Keep that directory when copying source examples.
    - Read the [source and license](application_examples/data/quadrotor_catalogues/README.md#source-and-license) of the snapshots.
    - Runtime distributions exclude these source-example inputs.
- For long studies, select an output directory explicitly. Importing the library creates no result folders.
