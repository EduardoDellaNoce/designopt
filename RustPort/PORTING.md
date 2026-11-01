# Native port development contract

The user authorized the Rust port and parallel agents on 22 October 2026.
After the first timed handoff, the user explicitly resumed work until completion.
The earlier 22:30 Europe/Berlin stop no longer applies.
Continue toward complete native functionality and relevant Python interfaces.
The parent and delegated model is GPT-6.1-Sol with xhigh reasoning and Standard service.
The user disabled Fast service. The parent verified the model settings before resuming work.
Do not change the model, reasoning effort, or service tier independently.
Complete and qualify the first workflow before expanding feature coverage.
Do not claim feature parity until the implemented behavior supports that claim.

## Shared interfaces for the first milestone

Core exports these names at its crate root:

- `DesignOptError`: `InvalidInput(String)`, `Numerical(String)`, `Evaluation(String)`, and `Io(String)` variants.
- `Result<T>`: the result alias using `DesignOptError`.
- `DesignBox::new(lower: Array1<f64>, upper: Array1<f64>) -> Result<DesignBox>`.
  Bounds are finite, nonempty, equally sized, and ordered. Fixed coordinates are valid.
- `DesignBox::lower()` and `upper()` return `&Array1<f64>`.
- `DesignBox::dimension() -> usize`, `lengths() -> Array1<f64>`, and `volume() -> f64`.
  Volume can overflow. High-level workflows must check computed measures.
- `DesignBox::contains(samples: ArrayView2<'_, f64>) -> Result<Array1<bool>>` uses inclusive bounds.
- `DesignBox::grow(domain: &DesignBox, rate: f64) -> Result<DesignBox>` moves each face by
  `rate * domain.lengths()` and clips it to the domain. The rate is finite and nonnegative.
- `sample_box(bounds: &DesignBox, count: usize, rng: &mut impl rand::Rng) -> Result<Array2<f64>>`.
  It produces one finite sample per row, including fixed coordinates.
- `DesignEvaluation::new(performance_deficit: Array2<f64>, physical_feasibility_deficit: Array2<f64>) -> Result<DesignEvaluation>`.
  Both groups have equal row counts. Zero-column groups are valid. Reject NaN and retain signed infinity.
- `DesignEvaluation::performance_deficit()` and `physical_feasibility_deficit()` return `&Array2<f64>`.
- `DesignEvaluation::n_samples() -> usize` returns the row count.
- `DesignEvaluator::evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation>`.
  Provide a blanket implementation for matching mutable closures.
- `score_deficits(deficits: ArrayView2<'_, f64>, weights: Option<ArrayView1<'_, f64>>) -> Result<(Array1<bool>, Array1<f64>)>`.
  Default good scores use the negative geometric mean of finite active margins.
  Bad scores use a stable Euclidean norm of weighted positive deficits.
  Labels come from deficits. An empty or all-inactive group scores -1 and is feasible.
  Positive infinity rejects a group. Negative infinity marks an inactive requirement.

All numerical crate interfaces use `ndarray` 0.17 and `f64`.
Store one design or response per row. Check dimensions at public boundaries.
Use Rust-native algorithms. Do not call Python or another numerical runtime from the numerical crates.
Use mutable callbacks without universal thread-safety requirements.
Retain optional diagnostics and distinguish ordinary termination from configuration errors.

## Parallel ownership

Each agent owns its assigned crate or source files, its component tests, and component documentation.
Do not edit another agent's files. The parent owns the workspace manifest, root documentation,
shared release notes, and final integration. Request interface additions through the final result.
Do not add stubs that report unsupported methods as successful implementations.

## Local toolchain

Rust executables are in `C:\Users\del\.cargo\bin`; prepend this folder to the process PATH.
Set `CARGO_HOME` to the repository root's ignored `.cargo-home` while fetching and building here.
Set `CARGO_TARGET_DIR` to the repository's `.artifacts/2026-10-22_rust-port/build` folder.
The installed stable compiler is Rust 1.99.1 for `x86_64-pc-windows-msvc`.
Visual C++ Build Tools are installed. Do not install or modify system toolchains.
Store test output in your own subfolder of `.artifacts/2026-10-22_rust-port`.
Do not run workspace-wide formatting while other agents are editing files.
Create complete new modules before exporting them from `lib.rs`.
Prepare new crates outside the workspace glob before moving their complete source into `crates`.
The workspace forbids unsafe code. The ndarray `s!` macro conflicts with that lint.
Use `slice_axis`, `slice_axis_mut`, `Axis`, and `Slice` for numerical slicing instead.
Standalone staging checks must retain the workspace lint settings.
