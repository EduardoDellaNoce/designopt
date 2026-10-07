# Physical applications

These source-checkout examples connect design variables to physical responses.
Follow [installation](../releasing.md#installation-and-registry-status).
Preserve the units documented by each model.
Read tutorial 01 for the mapping contract, the rules for design inputs and response outputs.

| Source module under `examples/application_examples/` | Result to inspect |
| --- | --- |
| `truss_analysis.py` | Displacements, stresses, reactions, strains, and bar forces for a loaded truss. |
| `engineering_applications.py` | A bead's descent time and car-crash response models. |
| `xray_session.py` | Two-variable crash projections, with optional images and result-table export. |
| `quadrotor_uav.py` | Drone performance and catalogue-based physical feasibility. |

```shell
uv run python examples/application_examples/truss_analysis.py
uv run python examples/application_examples/engineering_applications.py
```

The truss and bead examples use no external dataset. The adjacent
`examples/application_examples/data/XRayInputCarCrash.xlsx` configures the
X-Ray example. Running `xray_session.py` directly writes combined and per-projection figures, comma-separated values (CSV) results, and compressed NumPy archives (NPZ).
Outputs go under `RESULTS/XRay/`.
With a graphical user interface (GUI) backend, it also opens the interface.
A plotting backend is the implementation that renders figures or opens windows.
Importing `run()` evaluates without a display by default:

```python
from examples.application_examples.xray_session import run

result = run()
```

Pass `save_directory="my-results"` to export or `show=True` to display. All
three crash quantities retain active upper limits: signed energy margin and deformation
order have upper limit zero, and second-stage acceleration lies in `[0, 320]` metres per second squared (m/s²).
The energy margin subtracts available absorption from initial kinetic energy; nonpositive values satisfy the absorption requirement.
The deformation-order response is first-stage force minus second-stage force.
When first-stage force does not exceed second-stage force, second-stage acceleration is also the peak acceleration.
The order constraint therefore enforces the intended collapse order and this peak interpretation.
See [Box X-Ray](../xray.md) for readiness and export contracts.

The drone example uses the adjacent
`examples/application_examples/data/quadrotor_catalogues`
snapshots by default, or an explicit compatible `feasibility_data_folder`.
Preserve that directory when copying the Python source examples. The snapshots retain the original
catalogue values from the original engineering example. They are source-example inputs,
excluded from Python runtime distributions, and their redistribution rights
remain unresolved. Public release is blocked as recorded in that directory's
`provenance.json` data provenance record, which identifies the data source, the file hashes, and unresolved rights decisions.
Call `refresh_component_catalogues()` after changing catalogue bytes at the
same path.

The truss module also exposes `run_tube_designs()`: it samples radius in metres
and a bounded dimensionless wall fraction, then computes thickness as their
product. This avoids invalid independent radius/thickness draws. Material inputs use pascals (Pa) and kilograms per cubic metre (kg/m³).
Stress-to-yield and buckling ratios have an upper acceptance limit of one. A nonrepresentable available response raises a physical range
diagnostic. Application output always begins with one load-direction
displacement (zero when unloaded), then mass and element stress/buckling data.

<!-- example-source: application_examples/truss_analysis.py -->

[Tutorials](tutorials.md) · [Mathematical examples](simple.md) ·
[All examples](../examples.md)
