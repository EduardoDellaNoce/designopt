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

Every domain owns an `XRayResourceLimits` policy. Defaults cap a request at
128 variables, 256 quantities, 512 projection pairs, 250,000 samples per
plot, and 2,000,000 samples across one projection evaluation (including the
corresponding evaluator rows);
figures, estimated memory, wall time, export rows, and export bytes are also
bounded. `XRayDomain.plan_workload()` returns an immutable `XRayWorkPlan`
covering pairs, samples, evaluations, figures, memory, and export estimates
before any sample array is allocated. Workbook input
is additionally bounded by compressed and expanded bytes, archive member and
compression-ratio limits, worksheet rows/columns/cells, and theme XML bytes.
The ZIP preflight also rejects encryption, duplicate members, excess sheets,
and oversized declared worksheet dimensions before OpenPyXL opens the file;
the read-only row iterator enforces the same limits against actual content.
Workbook option and color literals inherit the shared text, nesting, and
element limits. `XRaySession.plan_optimization()` returns a separate immutable
`XRayOptimizationWorkPlan` covering both phase schedules, total evaluator
rows, the largest batch, and optimizer-owned retained/temporary memory.
Arbitrary memory allocated inside a caller's evaluator is outside that
ownership boundary.
`evaluate_projections` validates the complete workload before calling the
evaluator or allocating projection arrays. A shared `ResourceBudgetPolicy`
can only tighten the X-Ray defaults. Raising a default requires
`with_trusted_advanced_override`, its exact acknowledgement, and—when output
limits rise—an explicit destination; mandatory absolute caps still apply.
Limits cannot be disabled with `None` or an environment variable.

## Sessions and projections

`XRaySession` holds the runtime state for one domain: evaluated projections,
retained optimization results, and RNG state. `evaluate_projections(rng=...)`
computes the configured two-variable projections (`get_plot_desired_pairs`,
or every pairwise combination when unset) with the same sampling and
classification contracts as the selective-projection helper, and
`optimize(rng=...)` runs box solution-space optimization against the active
quantities of interest to update the solution box.
`reset_for_new_domain(domain=...)` rebinds a session to a new or edited
domain without losing accumulated configuration. `export_npz` and
`export_results_table` write the evaluated projections and a per-sample
results table headlessly, without going through the GUI.
Exports enforce exact retained row counts and conservative byte estimates
before opening a destination, then stage and atomically replace CSV/NPZ files.

## Interactive application

```python
from designopt.xray import create_xray_gui

controller = create_xray_gui(domain, session, rng=rng)
controller.show()
```

`create_xray_gui` builds an `XRayController` with Matplotlib sliders, buttons, checkboxes, and
click-and-drag bound editing on each projection axes.
Projection and optimization jobs run against isolated session snapshots on a
single background worker. Cooperative cancellation is checked between
projections. A supervising deadline releases the controller and permanently
discards a late result. Arbitrary third-party evaluator code cannot be forcibly
killed safely inside a Python thread, so a timed-out callback may continue in
isolation until it returns; the application never commits that result and does
not block shutdown waiting for it. The service rejects new jobs while that
timed-out callback still owns its only worker, preventing queued jobs from
timing out before they start.
Accordingly, `XRayOptimizationWorkPlan.hard_deadline_enforced` is false for the
current in-process application worker. A release policy requiring termination
of untrusted or indefinitely blocked callbacks must fail closed until a
separately reviewed, killable worker-process protocol exists.
`XRayController.optimize()` and `.save(directory)` mirror the domain's
`optimize` and export methods while additionally writing one 300 dpi PNG per
projection axes plus the combined figure. The `designopt-xray` console
script (`designopt-xray workbook.xlsx --evaluator module:function`) parses a
workbook, binds an importable evaluator reference, and opens the window
directly from the command line; `--seed` makes the projection sampling
reproducible.

The evaluator reference imports and executes user-provided Python code with
the permissions of the current process. Workbooks and evaluator modules must
therefore come from trusted sources. Workbook parsing uses read-only OpenPyXL,
preflights the XLSX ZIP container, and parses theme XML with `defusedxml`, but
those defenses do not sandbox callbacks. CSV exports prefix formula-like text
(`=`, `+`, `-`, `@`, tab, or carriage return) so spreadsheet applications do
not execute it as a formula by default.

In a full source checkout, `PythonPort/examples/application_examples/xray_session.py` provides a
runnable workbook walkthrough of
both the headless session API and the GUI export path — running it directly
(`uv run python examples/application_examples/xray_session.py`) writes the combined projections
figure plus one PNG per axes under `RESULTS/XRay/`. The example and workbook
are development assets and are not included in either distribution artifact.

## Known substitutions

The draggable-bound hit-test uses the domain's `PatchRelativeWidth`; arbitrary
`PatchOptions` remain accepted for compatibility but are not all interpreted
by the Matplotlib frontend. Export produces
PNG images and an `.npz` archive. `export_results_table` writes the results
table as CSV.
