# Physical applications

These source-checkout examples connect design variables to physical responses.
Follow [installation](../releasing.md#installation-and-registry-status), preserve the
units documented by each model, and read tutorial 01 for the mapping contract.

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
X-Ray example. Running `xray_session.py` directly writes its combined and
per-projection figures, CSV results, and NPZ data under `RESULTS/XRay/` and
opens the interface with a GUI-capable backend. Importing `run()` evaluates
headlessly by default:

```python
from examples.application_examples.xray_session import run

result = run()
```

Pass `save_directory="my-results"` to export or `show=True` to display. All
three crash quantities retain active upper limits: energy and deformation
order have upper limit zero, and maximum acceleration lies in `[0, 320]`.
See [Box X-Ray](../xray.md) for readiness and export contracts.

The drone example uses the adjacent
`examples/application_examples/data/quadrotor_catalogues`
snapshots by default, or an explicit compatible `feasibility_data_folder`.
Preserve that directory when copying the Python source examples. The snapshots retain the original
catalogue values. They are source-example inputs,
excluded from Python runtime distributions, and their redistribution rights
remain unresolved. Public release is blocked as recorded in that directory's
`provenance.json` data provenance record.
Call `refresh_component_catalogues()` after changing catalogue bytes at the
same path.

The truss module also exposes `run_tube_designs()`: it samples radius in metres
and a bounded dimensionless wall fraction, then computes thickness as their
product. This avoids invalid independent radius/thickness draws. Material
inputs use Pa and kg/m³; stress/yield and buckling ratios have upper acceptance
limit one. A nonrepresentable available response raises a physical range
diagnostic. Application output always begins with one load-direction
displacement (zero when unloaded), then mass and element stress/buckling data.

<!-- example-source: application_examples/truss_analysis.py -->

[Tutorials](tutorials.md) · [Mathematical examples](simple.md) ·
[All examples](../examples.md)
