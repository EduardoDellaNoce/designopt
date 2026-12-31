# Multidisciplinary design optimization

Use one engineering model to compare where an optimizer enforces feedback equations.
The native Rust crate supports explicit responses, implicit equations and a scalar cost.
Use a single optimizer or coordinate local optimizers from [designopt-point](../designopt-point/README.md).

## Run the feedback lesson

Use the workspace checkout. This crate is unpublished.
From the repository root, run

```shell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-mdo --example feedback
```

Append `-- --output feedback-results` to create a new folder for the records and plots.
The [lesson](examples/feedback.rs) solves a two-equation problem with a known minimum.
Compare the final design and cost first. Then compare the number of discipline rows.

| Formulation | What the optimizer controls |
| --- | --- |
| Multidisciplinary feasible (MDF) | Designs. Each trial solves the feedback equations. |
| Individual discipline feasible (IDF) | Designs and targets. Equalities match targets to computed responses. |
| Simultaneous analysis and design (SAND) | Designs and responses. Equalities enforce the governing equations. |
| All at once (AAO) | Designs, responses and targets. Equalities enforce both sets of equations. |

## Change physical units

The [conductor lesson](examples/conductor.rs) uses a vector output.
The wire reads the mean temperature rise. The limit applies to the peak.
Compare analytical derivatives with numerical probes in both unit systems.

```shell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-mdo --example conductor
```

Append `-- --output conductor-results` to save the numerical records.
A feasible design can occur even when the solver cannot find another acceptable step.

## Build a study

Declare inputs by name or component. Each row represents one design.
Each discipline receives columns in its declared input order.
Declare an output algebraic only when its explicit equation fully describes its physics.
See [the model definitions](src/problem.rs) and [the Sellar model with analytical derivatives](examples/support/sellar.rs).
Use [local states](src/states.rs) when a discipline must solve equations to return a response.
A full formulation can expose those states and residuals to the optimizer instead.

Use `analyze` to inspect feedback at fixed designs.
Use `solve` to optimize. The default uses numerical derivatives.
A warm start can reduce work but can also select a different equilibrium.
Check `success` and `feasible` before using a final design.
[Result records](src/results.rs) distinguish the final check from the best feasible trial.

Use `write_results` and `read_results` to inspect a run without the callbacks.
The [plot helper](examples/support/mod.rs) uses retained trials, including derivative probes.
The native archive has its own format. It cannot load Python studies.

## Coordinate local optimizers

The [Sellar lesson](examples/sellar_study.rs) compares methods on one nonlinear feedback problem.
Run it from the repository root. Choose a new output directory for each run.

```shell
cargo run --release --manifest-path designoptrs/Cargo.toml -p designopt-mdo --example sellar_study -- --output sellar-results
```

Append `--split` to assign each requirement to the discipline that computes its response.
Use `--max-discipline-rows 2500` to see which methods stop early.
In collaborative optimization, a tighter mismatch limit starts another system search.
The agreement error can level off during a stage and jump as the optimizer probes a new region.

Check the reference cost first. Inspect the agreement plot and the work spent before the first feasible check.
A small consistency error alone does not establish a minimum.
The [independent subspaces test](tests/aso.rs) uses a separate model without shared designs.

1. Choose a [distributed method](src/dispatch.rs). Start with `Decomposition::shared`.
2. Assign each local design component and term to its discipline by index.
3. Set [coordination limits](src/coordination.rs). A system trial can require many local solves.
4. Select [drivers](src/driver.rs) for the system and for individual disciplines where the method allows it.
5. Call `coordinate` with responses in declaration order. Check the last observation and any pending decisions.

Use `write_coordination_results` and `read_coordination_results` to inspect work without the model.
The plot helper reads the same checks from a live result or a reopened archive.
A custom solver must be supplied again to start another optimization.
