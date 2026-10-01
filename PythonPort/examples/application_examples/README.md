# Application examples: connect the code to physical systems

[All examples](../README.md) · [Tutorials](../tutorials/README.md) ·
[Mathematical examples](../simple_examples/README.md)

Here the variables describe a physical system: bar geometry, crash forces,
or drone components. A **model** predicts responses such as stress or
acceleration; a **requirement** sets an acceptable limit on those responses.
Several scripts evaluate a fixed design to explain the model before you
use it in an optimization workflow.

| Example | Physical problem | What to expect |
| --- | --- | --- |
| [truss_analysis.py](truss_analysis.py) | A triangular three-bar structure carries a downward load. How much does it move, and what stress develops? | Prints nodal displacements and bar stresses. `run()` also returns reactions, strains, and bar forces. Recommended first application. |
| [engineering_applications.py](engineering_applications.py) | A bead slides under gravity; a simplified vehicle absorbs crash energy through two deforming structures. | Running the file solves the bead's fastest-descent curve and prints analytical/numerical travel times. Import `car_crash_2d` or `car_crash_5d` to evaluate crash energy, acceleration, and deformation order. |
| [xray_session.py](xray_session.py) | Which combinations of crash forces, vehicle mass, and deformation distances meet the configured limits? | Evaluates two-variable views of the five-variable design space and saves projection images and result data. Uses the adjacent workbook. |
| [quadrotor_uav.py](quadrotor_uav.py) | How do component choices affect a drone carrying a payload, and are those choices compatible with component catalogues? | Prints performance and physical-feasibility responses for a reference design using adjacent catalogue snapshots. |

From `PythonPort`, after [environment setup](../../README.md#installation-and-availability):

```shell
uv run python examples/application_examples/truss_analysis.py
uv run python examples/application_examples/engineering_applications.py
uv run python examples/application_examples/xray_session.py
uv run python examples/application_examples/quadrotor_uav.py
```

The truss and bead-slide examples need no external data. Read tutorial 01 for
the design-to-response mapping pattern and tutorial 02 before exploring
acceptable regions. Input units and returned response columns are documented
in each model function; keep those units when modifying a design.

## Car-crash workbook and figures

[data/XRayInputCarCrash.xlsx](data/XRayInputCarCrash.xlsx) configures the X-Ray
example's variables and requirements. The script resolves it relative to its
own file, so it also works when launched from another directory.

Running `xray_session.py` saves the combined projection figure, one 300 dpi
PNG per projection, `results.csv`, and `data.npz` under `RESULTS/XRay/`
relative to your current working directory. It also opens the interactive interface when using a GUI-capable plotting
backend. For a headless run without files, import the function instead.
From a Python session in `PythonPort`:

```python
from examples.application_examples.xray_session import run

result = run()  # Evaluate without writing files or opening a window.
```

Pass `save_directory="my-results"` to save the export bundle, or `show=True`
to open the interactive interface. See [Box X-Ray](../../docs/xray.md).
Blank initial solution bounds select the central half of each design range.
The unavailable energy/order lower limits remove only those bounds. Both
requirements remain active with upper limits of zero; maximum acceleration
is constrained to `[0, 320]`.

## Drone catalogues

The default catalogues are Python-local snapshots in
[data/quadrotor_catalogues](data/quadrotor_catalogues/README.md). Keep this data
directory alongside the example when copying a Python source checkout. The
model resolves it relative to its own file, so it works from another working
directory. The snapshots preserve the
original catalogue values and the shared 13-variable model definition. These
source-example inputs are not included in Python runtime distributions.

The snapshots derive from imported commercial-component data whose
redistribution rights remain unresolved. Their
[provenance record](data/quadrotor_catalogues/provenance.json) retains the file
hashes. Public release is blocked until rights are resolved or
an approved replacement is supplied; the Python code's license does not grant
rights in these data.

The model's `feasibility_data_folder` argument accepts another compatible
catalogue directory. After editing catalogue files at the same path, call
`refresh_component_catalogues()` before evaluating again.
