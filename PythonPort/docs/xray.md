# Box X-Ray

Box X-Ray evaluates and visualizes two-variable projections of a design
space against quantities-of-interest limits, so a design box can be
inspected and dragged interactively. The reusable, headless-capable
computation engine is `designopt.sso.xray`. The interactive Matplotlib controller is the separate
`designopt-xray` application under `apps/`, which owns no computation of its
own so the frontend can be replaced without touching the engine. For the
solution spaces X-Ray projects, see
[Solution-space optimization](solution-space-optimization.md).

## Domain configuration

`XRayDomain` holds design variables (`DesignVariable`), quantities of
interest with acceptable limits (`QuantityOfInterest`), constant system
parameters (`DesignParameter`), the design space and solution box, and the
evaluator bound to the problem. It exposes 21 configuration properties with
CamelCase aliases through `configure(**options)`, plus focused setters
(`set_design_variables`, `set_quantities_of_interest`,
`set_system_parameters`, `set_solution_box`, `set_plot_desired_pairs`) and
matching `update_*`/`get_*` pairs for incremental edits from a GUI or a
script. `with_solution_box` returns a modified copy without mutating the
original domain.

A domain can be built directly from the dataclasses, or parsed from a
five-sheet Excel workbook with `parse_xray_workbook(path, evaluator=...)`,
which returns a `(XRayDomain, XRaySession)` pair. Workbook parsing handles
comma-decimal locales and resolves theme/tint colors through a COM-free
OpenPyXL pipeline.

## Sessions and projections

`XRaySession` holds the runtime state for one domain: evaluated projections,
retained optimization results, and RNG state. `evaluate_projections(rng=...)`
computes the configured two-variable projections (`get_plot_desired_pairs`,
or every pairwise combination when unset) by delegating to
`designopt.sso.plotting.evaluate_selective_projection` internally, and
`optimize(rng=...)` runs box solution-space optimization against the active
quantities of interest to update the solution box.
`reset_for_new_domain(domain=...)` rebinds a session to a new or edited
domain without losing accumulated configuration. `export_npz` and
`export_results_table` write the evaluated projections and a per-sample
results table headlessly, without going through the GUI.

## Interactive application

```python
from designopt.xray import create_xray_gui

controller = create_xray_gui(domain, session, rng=rng)
controller.show()
```

`create_xray_gui` builds an `XRayController` with Matplotlib sliders, buttons, checkboxes, and
click-and-drag bound editing on each projection axes.
`XRayController.optimize()` and `.save(directory)` mirror the domain's
`optimize` and export methods while additionally writing one 300 dpi PNG per
projection axes plus the combined figure. The `designopt-xray` console
script (`designopt-xray workbook.xlsx --evaluator module:function`) parses a
workbook, binds an importable evaluator reference, and opens the window
directly from the command line; `--seed` makes the projection sampling
reproducible.

See `examples/xray_session.py` for a runnable workbook walkthrough of
both the headless session API and the GUI export path — running it directly
(`uv run python examples/xray_session.py`) writes the combined projections
figure plus one PNG per axes under `RESULTS/XRay/`.

## Known substitutions

The draggable-bound hit-test uses a fixed tolerance band rather than the
domain's `PatchRelativeWidth`/`PatchAlpha`/`PatchOptions` configuration,
which is accepted and validated but not yet read by the GUI. Export produces
PNG images and an `.npz` archive. `export_results_table` writes the results
table as CSV.
