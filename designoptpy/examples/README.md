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
- Some mathematical and physical examples contain advanced studies that take longer to run.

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
The sphere and truss scripts also record the run in a new folder below `RESULTS` in the current folder
(see [run records](#default-runs-fast-first-runs-and-run-records)).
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

## Default runs, fast first runs, and run records

The default call of each example runs the full example configuration, the study as designed.
It therefore shows the method working, not a shortened preview.
The tutorial defaults are the lesson configurations.
Some example studies are long; the [run-time table](#relative-run-times) compares them.

- Each long study defines a module constant `FAST_FIRST_RUN` with small settings.
  Its module docstring shows the call.
- `uv run python <script> --fast-first-run` runs these small settings directly.
- From Python, pass them as keywords, for example `run(**FAST_FIRST_RUN)`.
  Then you can still change any other keyword.
- Smaller settings reduce work and can change solution quality.

Direct execution of an application or simple example records the run:

- The script writes a new `RESULTS/<workflow>/<timestamp>` folder below the current folder and prints its path.
- The folder holds `Console Output.txt` with the printed results and progress records.
  A workflow with default figures also saves them there.
- The X-Ray examples instead save their exports in a new folder below `RESULTS/XRay` or `RESULTS/XRayStoredData`.
- `geometric_models.py` and `visualize_benchmark_functions.py` only print a few values and write no file.
- The tutorials write no file.
- To write no file, import the function and call it without `results_folder`.
- Tests pass their own small budgets and write only into temporary folders.

### Relative run times

The table gives the time of one direct script run, `uv run python examples/<folder>/<file>`, as a multiple of the
`solution_space_sphere.py` run.
The values come from one run of each script on one development computer without other heavy work.
Each time includes the start of the interpreter and the imports, which are most of the work of the shortest scripts.
Another computer or another load changes the times, so read the values as rough ratios.
The tutorials are all short; the [tutorial guide](tutorials/README.md#relative-run-times) compares them.

| Script | Default run | `--fast-first-run` | Length of the default run |
| --- | --- | --- | --- |
| `simple_examples/solution_space_sphere.py` | 1 (reference) | none | short |
| `simple_examples/geometric_models.py` | about 0.4 | none | short |
| `simple_examples/point_optimization.py` | about 0.5 | none | short |
| `simple_examples/product_family_design.py` | about 0.5 | none | short |
| `simple_examples/visualize_benchmark_functions.py` | about 0.6 | none | short |
| `simple_examples/data_to_model_to_solution_space.py` | about 0.8 | none | short |
| `simple_examples/inspect_optimization_decisions.py` | about 2 | none | short |
| `simple_examples/benchmarking_solution_compensation_spaces.py` | about 140 | about 2 | long |
| `simple_examples/benchmarking_surrogate.py` | about 150 | about 1.5 | long |
| `application_examples/engineering_applications.py` | about 0.4 | none | short |
| `application_examples/quadrotor_uav.py` | about 0.4 | none | short |
| `application_examples/truss_analysis.py` | about 0.6 | none | short |
| `application_examples/xray_session.py` | about 2 | none | short |
| `application_examples/xray_stored_data.py` | about 3 | none | short |
| `application_examples/uav_seed_search.py` | about 4 | none | short |
| `application_examples/continuous_area_stiffness.py` | about 1700 (estimate) | about 7 | very long |
| `application_examples/uav_product_family.py` | about 3000 | about 20 | very long |

The default continuous-area study is too long for one timed run, so its value is an estimate.
The four runs with 500 samples (division counts 1 to 4) and the run with 4 divisions and 100 samples were timed one by one.
The growth of the time with the sample count at 4 divisions scales them to the other sample counts, and the estimate sums the 20 runs. The 4-division runs are the most expensive,
and corner removal takes most of their time. Most of the fast first run is the export of the figures of each run.

The default drone product-family row was measured without figures (`create_figures=False`); the figures add to it.
Its component searches (step 2) took about four fifths of that run and the metaheuristic study about one eighth.

The X-Ray rows were measured with the window platform of Qt set to `offscreen`, so the window closed at once.
An interactive run lasts until you close its window.

The learning workflows accept `results_folder="RESULTS"` to record a run from Python.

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
  The `examples` Nox session, a separate check group, runs the scripts without a display in temporary directories.
  A script with `FAST_FIRST_RUN` runs there with `--fast-first-run`, so the check stays short.
  See [local checks](../CONTRIBUTING.md#local-checks).
- Application inputs reside under `application_examples/data`.
    - Drone snapshots, saved copies of catalogue data, reside in its `quadrotor_catalogues` subdirectory.
    - Keep that directory when copying source examples.
    - Read the [source and license](application_examples/data/quadrotor_catalogues/README.md#source-and-license) of the snapshots.
    - Runtime distributions exclude these source-example inputs.
- Importing the library or an example creates no result folders.
