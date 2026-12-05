# designopt-xray

`designopt-xray` is the native Box X-Ray: it shows why a design box is or is not a solution space.
Each projection samples two displayed variables across the design space and every other variable inside the
selected box. The plots therefore show how the hidden variables affect each requirement, pair by pair.
You can move the box bounds, see which samples become bad, and run box solution space optimization (SSO).
X-Ray works with a compiled Rust model or with stored observations, and it needs no Python.
The optional desktop window uses egui.

Finite samples are evidence. They do not certify every design of a continuous box.

## Install and run the demo

From `designoptrs`:

```shell
cargo run -p designopt-xray --features gui -- --demo --seed 4                   # interactive window
cargo run -p designopt-xray -- --demo --headless --optimize --output xray-study  # no window
cargo run -p designopt-xray -- --help
```

The demo model evaluates the squared radius and the coordinate sum of three variables.
`--workbook FILE --evaluator ID` reads a workbook configuration, and `--session FILE` restores a saved session.
A workbook with a `Stored Samples` sheet needs no evaluator. Exports never overwrite existing files.
In a Rust project, add the crate with `cargo add designopt-xray`, and the `gui` feature for the window.

The examples crate ships a crash-analysis workbook with its compiled model:

```shell
cargo run -p designopt-examples --features gui --bin application_crash_workbook -- --gui
```

## Use the engine with a Rust model

```rust
use designopt_xray::{
    DesignVariable, JobControl, MeasureResponse, MeasuresEvaluator, QuantityOfInterest, XRayConfig,
    XRayDomain, XRaySession, compute_projections,
};
use ndarray::{Array2, ArrayView2};

/// The model: one design per row in, one raw measure per row out (the squared radius).
fn squared_radius(
    samples: ArrayView2<'_, f64>,
    _parameters: &[f64],
) -> designopt_core::Result<MeasureResponse> {
    let values = Array2::from_shape_fn((samples.nrows(), 1), |(r, _)| {
        samples.row(r).iter().map(|x| x * x).sum()
    });
    Ok(MeasureResponse::performance_only(values))
}

fn main() -> designopt_xray::Result<()> {
    let variables = vec![
        DesignVariable::new("x", -1.0, 1.0, -0.3, 0.3)?, // design space, then box bounds
        DesignVariable::new("y", -1.0, 1.0, -0.3, 0.3)?,
    ];
    let quantities = vec![QuantityOfInterest::new("squared_radius", f64::NEG_INFINITY, 0.5)?];
    let domain = XRayDomain::new(XRayConfig::new(variables, quantities, "my.compiled.model")?)?;
    let mut model = MeasuresEvaluator { evaluator: squared_radius };
    let control = JobControl::new(60.0)?; // cooperative time limit in seconds
    let result = compute_projections(&domain, &mut model, 4, &control)?; // seed 4
    let mut session = XRaySession::new(domain);
    session.commit_projections(result)?;
    assert!(session.projections_current());
    Ok(())
}
```

The example also needs the `designopt-core` and `ndarray` crates.
`MeasuresEvaluator` turns raw measures into deficits with the limits of each quantity.
A nonpositive deficit meets the requirement, and positive infinity marks a rejected model response.

## Capabilities

| Task | Entry points | When to use it |
| --- | --- | --- |
| Inspect a model | `compute_projections`, `compute_projections_with_sampler` | A compiled model. The built-in samplers are `uniform` and `latin-hypercube`; a custom `ProjectionSampler` declares its own policy. |
| Inspect data without a model | `XRaySampleData`, `XRayDomain::from_stored_data`, `compute_stored_projections`, `trim_stored_box` | Measured or precomputed rows. Projections select existing rows, and the trim finds a box of observed valid rows. |
| Optimize the box | `XRaySession` with `XRayWorker` jobs, `trim_stored_box` | Box SSO for a model, or the observed-only trim for stored data. |
| Keep work cheap after an edit | `relabel_projections`, `compute_projections_reusing` | Relabel after a limit or activation edit without a model call; with `reuse_unchanged_projections`, reuse the pairs that a box-bound edit did not change. |
| Cut the model calls | `XRayConfig::batch_across_pairs` | A model with a large fixed cost per call: batches span pairs, with unchanged samples and labels. |
| Use several threads | `compute_projections_in_parallel`, `XRayWorker::set_workers` | Expensive models: pairs run in parallel with results equal to one thread. |
| Work in the background | `EvaluatorRegistry`, `XRayWorker`, `JobControl` | A desktop launcher: one job at a time, cooperative cancellation and deadline. |
| Read and write files | `workbook::read_xray_workbook`, `XRaySession::export_bundle`, `export_session`, `results_workbook`, `diagnostic_archive` | XLSX and OpenDocument workbooks shared with DesignOptPy, CSV and SVG bundles, portable JSON sessions, and exact native archives. |
| Show the window | `gui::run_native` (feature `gui`) | Interactive editing of bounds, limits, and pairs. The `gui` module documents the controls. |

## Evidence stays truthful

- **Freshness.** A computation copies its configuration and returns a complete result; it never changes the live
  session. A commit fails when the inputs changed meanwhile. `projections_current()` and `optimization_current()`
  tell whether retained evidence still describes the current inputs. Display-only edits keep evidence current.
- **Declared inputs.** A configuration stamp covers the declared inputs only. Bind an `InputProvider` that declares
  every result-affecting model value. Otherwise `ConfigurationStatus::provenance_verifiable` stays false.
- **Labels.** Performance and physical feasibility deficits stay separate. The `RequirementSpace` (default `Omega2`)
  decides which samples are acceptable and useful. Positive infinity in either group marks a rejected evaluation.
- **Cooperative stops.** Cancellation and the deadline are checked between batches and pairs. No check can interrupt
  model code that is already running. No partial or over-deadline result is committed.
- **Seeds.** Native ChaCha8 seeds replay native draws. They do not reproduce NumPy random draws of DesignOptPy.

## Reference

- The crate documentation states the rules of each type and function, including the workbook schema, the display
  options, the export formats, and the resource limits. Build it with
  `cargo doc -p designopt-xray --features gui --open`.
- The Box X-Ray workbook schema is shared with the
  [DesignOptPy X-Ray application](../../../designoptpy/apps/designoptpy-xray/README.md), so one workbook opens in
  both. The `workbook` module documents the sheets and the value rules.
- `cargo test -p designopt-xray --features gui` includes the headless window checks; automated checks open no window.
