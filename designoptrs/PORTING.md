# Native development contract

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
Write progress records through the `log` facade. A library crate never prints and never installs a logger.

## Local toolchain

DesignOptRs requires a current stable Rust toolchain and a platform linker.
On Windows, use the `x86_64-pc-windows-msvc` toolchain with the Microsoft C++ build tools, which supply the linker.
Local qualification uses Rust 1.99.1 on Windows with the Microsoft C++ linker.
The commands in the DesignOptRs guides use the installed toolchain. They do not install or change a toolchain.

Make sure that `cargo` is on `PATH`.
The rustup installer puts `cargo` in `%USERPROFILE%\.cargo\bin` (PowerShell: `Join-Path $env:USERPROFILE '.cargo\bin'`).
This PowerShell command adds that folder to `PATH` for the current process only:

```powershell
$env:PATH = (Join-Path $env:USERPROFILE '.cargo\bin') + ';' + $env:PATH
```

If `cargo` is installed in another folder, put that folder on `PATH` instead.

`CARGO_HOME` is optional. Set it to the ignored `.cargo-home` folder of the repository root to keep a repository-local registry cache.
Without it, Cargo keeps downloaded crates in its default folder `%USERPROFILE%\.cargo`.
`xtask` gives `.cargo-home` to every Cargo command that it starts (see [qualification.md](qualification.md)).
Without `CARGO_TARGET_DIR`, Cargo builds into `designoptrs/target`, which Git ignores.

Store test output in a new folder below the ignored `.artifacts` folder of the repository root.
Name the folder `YYYY-MM-DD<-HH-MM-SS>_descriptive-name`. The time part is optional.
`.artifacts` is disposable scratch space. Anything in it can be deleted at any time.
Do not make a task depend on a folder that an earlier task created there.

Create complete new modules before exporting them from `lib.rs`.
Prepare new crates outside the workspace glob before moving their complete source into `crates`.
The workspace forbids unsafe code outside the `ffi` module of `designopt-capi`. The ndarray `s!` macro conflicts with that lint.
Use `slice_axis`, `slice_axis_mut`, `Axis`, and `Slice` for numerical slicing instead.
Standalone staging checks must retain the workspace lint settings.
