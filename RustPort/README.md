# DesignOpt Rust workspace

This workspace implements DesignOpt numerical methods in Rust.
Native numerical crates run without a Python runtime.
Optional Python bindings expose selected Rust workflows to Python users.

The port is under active development. Feature parity is not yet established.
The Python implementation under `../PythonPort` defines the behavior being ported.
Each implemented method documents its algorithm, numerical domain, and result signals.

## Choose a component

| Component | Responsibility |
| --- | --- |
| [Core](crates/designopt-core/README.md) | Checked arrays, boxes, requirements, mappings, sampling, differentiation, integration, filtering, and geometry. |
| [Point optimization](crates/designopt-point/README.md) | Local, population, constrained, linear/quadratic, least-squares, and multiobjective methods. |
| [Solution spaces](crates/designopt-sso/README.md) | Box and component workflows, composite evaluators, product families, and batch studies. |
| [Regions](crates/designopt-regions/README.md) | Native and custom region geometry, detached callback snapshots, sampling, and geometric evidence. |
| [Surrogates](crates/designopt-surrogate/README.md) | Native predictive models, uncertainty, validation, acquisitions, and learning workflows. |
| [Trusses](crates/designopt-truss/README.md) | Sparse structural analysis, physical rejection, conditioning evidence, and parametric models. |
| [Engineering applications](crates/designopt-applications/README.md) | Native quadrotor physics and fleet costs with caller-supplied catalogue boundaries. |
| [Input/output](crates/designopt-io/README.md) | Bounded archives, exact numerical arrays, CSV, and native workbook tables. |
| [Plotting](crates/designopt-plotting/README.md) | Native SVG scientific figures and design overlays. |
| [X-Ray](crates/designopt-xray/README.md) | Headless projection/session engine, workbook and session exchange, and optional native desktop interface. |
| [Python interfaces](python/README.md) | Optional NumPy interfaces over native algorithms. |

Start with the [native tutorials and applications](crates/designopt-examples/README.md).
Each component owns its numerical tests and states its remaining limits.

## Use the Rust libraries

Add the numerical crates you need as path dependencies in another Rust project.
Set each path to the corresponding folder in your local copy:

```toml
[dependencies]
designopt-core = { path = "../designopt/RustPort/crates/designopt-core" }
designopt-point = { path = "../designopt/RustPort/crates/designopt-point" }
ndarray = "0.17"
```

The [bounded quadratic example](crates/designopt-point/examples/bounded_quadratic.rs)
shows a complete native objective, analytic gradient, progress callback, and result inspection.
Run it from the repository root:

```shell
cargo run --manifest-path RustPort/Cargo.toml -p designopt-point --example bounded_quadratic
```

Python is optional. These path dependencies do not enable the Python extension or desktop interface.
Crate archives and local builds do not establish registry publication readiness.

## Native conventions

Design and response matrices store one sample per row.
Numerical values use `f64`, Rust's double-precision floating-point type.
Shared `DesignBox` and evaluation records check dimensions and invalid data at boundaries.
Mutable callback traits support counters, caches, and external models without universal thread requirements.

`Result::Ok` means that a method returned an outcome. It does not imply convergence or feasibility.
Inspect the method's termination, physical feasibility, and certificate fields before using its design.
Unavailable data uses `Option`, whose missing value is `None`.
Documented infinity and NaN signals retain their numerical meanings.
Finite samples provide evidence. They do not prove requirements throughout a continuous design region.

Stochastic methods receive explicit generators or seeds.
Native ChaCha8 seeds do not produce NumPy's samples.
History and retained-array controls do not change actual work counts.
Reduced searches can change selected geometry or solution quality. Their options state this tradeoff.

## Development

Use a current stable Rust toolchain and a platform linker.
Local qualification uses Rust 1.99.1 on Windows with the Microsoft C++ linker.
Run these commands from this directory:

```shell
cargo test --workspace
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
```

Use the [local qualification guide](qualification.md) for separate behavior, static, package, Python, and GUI checks.
Qualification results belong under the repository's ignored `artifacts` directory.
The native examples need no Python environment. The X-Ray desktop interface is an explicit optional feature.

## Python interfaces

Use [the optional package guide](python/README.md) to build a wheel with maturin.
Import the package as `designopt_rust`. Numerical crates do not load Python.
The extension preserves copied inputs, callback exceptions, and missing diagnostic values.
It is independent of the existing `PythonPort` installation.
