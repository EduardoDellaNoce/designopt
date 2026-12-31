# DesignOptPy examples

## Start here

1. [Map designs to outputs](tutorials/tutorial_01_system_mapping.py). Use requirements to classify each design.
2. [Grow a box of good designs](tutorials/tutorial_02_box_solution_space.py). Compare it with the exact largest box.
3. [Validate a box with new samples](solution_spaces/solution_space_sphere.py). Change `validation_samples` and inspect the interval.

Each script explains the problem and its limits in its module docstring.
[Run a script](#run-a-script) or [inspect its result in Python](#use-an-example-from-python).

## Choose a topic

| I want to… | Start with | Explore |
| --- | --- | --- |
| Learn the workflow in order | [System mapping](tutorials/tutorial_01_system_mapping.py) | [Tutorials and starting recipes](tutorials/README.md) |
| Find one design | [Point optimization](tutorials/tutorial_06_point_optimization.py) | [Optimization algorithms](optimization_algorithms/README.md) and [comparisons](optimization_algorithms/comparisons/README.md) |
| Optimize coupled models | [Coupled analysis](multidisciplinary_optimization/coupling.py) | [Multidisciplinary design optimization](multidisciplinary_optimization/README.md) |
| Find ranges of good designs | [Box inside a sphere](solution_spaces/solution_space_sphere.py) | [Solution spaces](solution_spaces/README.md) |
| Fit a model to data | [Linear model](surrogate_models/surrogate_linear_model.py) | [Surrogate models](surrogate_models/README.md) |
| Share components across products | [Shared intervals and cost](product_families/product_family_design.py) | [Product families](product_families/README.md) |
| Sample or classify designs | [Sampling methods](numerical_tools/sampling_methods.py) | [Numerical tools](numerical_tools/README.md) |
| Work with physical units | [Truss analysis](application_examples/truss_analysis.py) | [Engineering applications by physical model](application_examples/README.md) |
| Compare methods across problems | [Explore benchmark functions](research_studies/visualize_benchmark_functions.py) | [Research studies and benchmarks](research_studies/README.md) |

## Run a script

Set up the workspace as described in [CONTRIBUTING.md](../CONTRIBUTING.md#set-up). Then, from `designoptpy`:

```shell
uv run python examples/tutorials/tutorial_01_system_mapping.py
uv run python examples/solution_spaces/solution_space_sphere.py
uv run python examples/application_examples/truss_analysis.py
```

These three print their results and open no window.

| Script option | Effect |
| --- | --- |
| `--no-save` | Writes no file. Every script accepts it. |
| `--no-show` | Opens no window. The figures are still saved. Only scripts with figures or a window accept it. |
| `--fast-first-run` | Runs the small settings of `FAST_FIRST_RUN`. Only scripts that define this constant accept it. |

A script rejects an option that it does not use. Check `--help` for supported options.
For scripts with figures or windows, use `--no-show` on a computer without a display.

## Use an example from Python

Start Python in `designoptpy`. Import an entry function, call it, and inspect the returned record:

```python
from examples.solution_spaces.solution_space_sphere import run

box, validation = run(results_folder=None)  # Print the results and write no file.
print(box.lower, box.upper, validation.purity_interval)
```

Importing a module starts no study. Some scripts call several entry functions. Each module docstring describes the calls.
The entry functions take the same output choices as keywords:

- `results_folder` sets the parent of the run folder. The default is `"RESULTS"`. `None` writes no file.
- `show_figures=False` opens no window.
- `keep_figures=True` keeps the figures open after the call returns, for work at a Python prompt.
  With `show_figures=True`, the windows open and the call returns without waiting.
  With `show_figures=False`, call `matplotlib.pyplot.show()` to display them later.
- With `results_folder=None` and both figure options false, a function draws no figure.

The output options do not change the numerical results.
Set a breakpoint in an entry function to inspect each algorithm step in a debugger.

## What a run saves

- A run creates `RESULTS/<workflow>/<timestamp>` below the current folder and prints its path first.
- `Console Output.txt` holds a copy of the console output.
- Each figure is a Portable Network Graphics (PNG) file at 200 dots per inch. Some studies also save PDF files.
  Beside each image, `<name>.pickle.gz` is an editable figure file.
  [`load_figure`](../packages/designoptpy-core/src/designoptpy/core/plotting/figures.py) opens it again as a live figure,
  and its docstring states the limits. Load only files that you made or trust, because loading a pickle can run code.
- Many scripts also write `Results.json`: the settings and the numerical results in one strict JSON file
  ([`write_run_results`](../packages/designoptpy-core/src/designoptpy/core/io/run_results.py)).
- Input data, such as an X-Ray workbook or a case table, is copied into the run folder. Source files are never copied.
- An entry function checks its own inputs before it creates the run folder, so an invalid input creates no folder.

Each script docstring lists the files of its run.

The windows open last. While the run folder is open, it copies the console output of the whole process into `Console Output.txt`.
The windows open after it closes, so the log is complete and an open window does not hold the console.
The run ends when you close the windows.

## Default runs and fast first runs

Each script runs the full study by default. Some studies take hours.
The [November 2026 measurements](run_times.md) compare run times for a subset of scripts.
Each long study defines a module constant `FAST_FIRST_RUN` with small settings, and its module docstring shows the call.

- From a shell: `uv run python <script> --fast-first-run --no-save --no-show`.
- From Python, keyword settings: `run(**FAST_FIRST_RUN)`. You can still change other keywords.
- For an options record, use `run_surrogate_sweep(FAST_FIRST_RUN)` in [the surrogate benchmark](research_studies/benchmarking_surrogate.py)
  or `run(FAST_FIRST_RUN)` in [the drone family study](application_examples/uav_product_family.py).
  Change other settings with `dataclasses.replace(FAST_FIRST_RUN, ...)`.

Smaller settings reduce work and can change solution quality.

## If the first run fails

- **Import or setup failure.** Run the examples from `designoptpy` after the [source installation](../CONTRIBUTING.md#set-up).
  The example modules are source files under `examples/`; the installed packages do not contain them.
- **Shape diagnostic.** Keep design arrays `(n_samples, n_variables)` and response arrays `(n_samples, n_measures)`,
  also for one measure. Complex values are rejected, also with zero imaginary parts.
- **Budget exhausted or solver unsuccessful.** Inspect `status`, `success`, and the evaluation counts of the result.
  A feasible incumbent from a limited search does not establish an optimum.
  Check a solution space with new, independent samples; a sampled fraction does not prove that unsampled designs are good.
- **No display, or a run waits for a window.** Use `--no-show`, or `show_figures=False`.
  Set `MPLBACKEND=Agg` before Python starts, and choose a writable `results_folder`.

## Data

Some examples read packaged input files. Each data folder states the format, source, and license of its files:
[tutorials/data](tutorials/data/README.md), [surrogate_models/data/model_data_workbooks](surrogate_models/data/model_data_workbooks/README.md),
[surrogate_models/data/noisy_linear_data](surrogate_models/data/noisy_linear_data/README.md),
[application_examples/data/quadrotor_catalogues](application_examples/data/quadrotor_catalogues/README.md),
and [research_studies/data](research_studies/data/README.md).
Keep a data folder beside its script when you copy an example. The installed packages do not contain these inputs.

The scripts are licensed under MIT OR Apache-2.0, as the library is.
