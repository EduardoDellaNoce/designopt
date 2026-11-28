# DesignOptRs

DesignOptRs is the Rust implementation of the DesignOpt numerical methods.
Native numerical crates run without a Python runtime.
Python, C++, and Julia interfaces expose native workflows to other languages.
The C++ interface requires C++17 or later.
The C++ and Julia interfaces use a shared C application binary interface (ABI), without Python.

Python keeps its separate PyO3 conversion path. The adapters share native policy names,
constrained callback applicability, and named counter evidence without a universal conversion layer.
Language-specific array, object, metadata, and exception behavior stays in each host adapter.

DesignOptRs is under active development. DesignOptPy, the Python implementation, is the reference implementation.
DesignOptPy implements the same methods in Python.
DesignOptRs ports confirmed DesignOptPy behavior through the checklist in [CONTRIBUTING.md](CONTRIBUTING.md#promote-a-designoptpy-behavior).
DesignOptPy marks public items without a DesignOptRs counterpart as Not yet in DesignOptRs, and its SciPy, scikit-learn, and SymPy adapters as Python only, because DesignOptRs fills their roles with native algorithms (`designoptpy/README.md`, section "Stability labels").
Earlier alignments with DesignOptPy covered region policies, component trimming, truss conditioning, stored-observation X-Ray workflows, and public names.
Option values and native result names have one spelling, usually hyphenated, and bindings report the native names unchanged. These names agree exactly with DesignOptPy: the Runge-Kutta methods such as `ForwardEuler` and `3/8Rule`, the distance names of SciPy such as `sqeuclidean` and `cityblock`, the Gaussian selectors `length_scale`, `signal`, `noise`, and `shape`, the requirement spaces `Omega0` to `Omega3`, and the line search kind `backtracking_search`. Point method names use the hyphenated spelling of DesignOptPy, such as `quasi-newton` and `slp`. Solver status and stop-reason values keep the underscores of DesignOptPy.
Prepared conversion settings, row-wise box volumes, exact box trials, and separate trimming clocks remain in use.
Each implemented method documents its algorithm, numerical domain, and result signals.
The applicable source changes are integrated and locally qualified with native and fresh-wheel behavior checks.
Performance comparisons distinguish unchanged work from changed algorithms and unavailable comparisons.
These checks do not establish complete parity with DesignOptPy. Historical timings do not qualify the changed source.

Budgets of designs are the only caps on model evaluations. Evaluators report their row counts as metadata.
Component trimming defaults to reduced passes, and box trimming defaults to full passes, as in DesignOptPy.
C++ and Julia reach truss analysis through the generic bridge call.
Python alone exposes plotting, X-Ray, and scientific file and table IO, because the host languages own those.
No binding exposes `designopt-applications`.
Region policies state their own defaults and their effects on later growth and seeded searches.
Native exact geometry and checked numerical kernels remain separate from NumPy-specific optimizations.

## Choose a component

| Component | Responsibility |
| --- | --- |
| [Core](crates/designopt-core/README.md) | Checked arrays, boxes, requirements, mappings, sampling, differentiation, integration, filtering, and geometry. |
| [Point optimization](crates/designopt-point/README.md) | Local, population, constrained, Bayesian, linear/quadratic, least-squares, and multiobjective methods. |
| [Solution spaces](crates/designopt-sso/README.md) | Box and component workflows, composite evaluators, product families, and batch studies. |
| [Regions](crates/designopt-regions/README.md) | Native and custom region geometry, detached callback snapshots, sampling, and geometric evidence. |
| [Surrogates](crates/designopt-surrogate/README.md) | Native predictive models, uncertainty, validation, acquisitions, and learning workflows. |
| [Trusses](crates/designopt-truss/README.md) | Sparse structural analysis, physical rejection, conditioning evidence, parametric models, and topology catalogues. |
| [Engineering applications](crates/designopt-applications/README.md) | Native quadrotor physics and fleet costs with a bundled catalogue or caller-supplied boundaries. |
| [Input/output](crates/designopt-io/README.md) | Bounded archives, exact numerical arrays, CSV, and native workbook tables. |
| [Plotting](crates/designopt-plotting/README.md) | Native SVG scientific figures, design overlays, optimization progress views, frame animations, and optional GIF export. |
| [X-Ray](crates/designopt-xray/README.md) | Headless projection/session engine, workbook and session exchange, and optional native desktop interface. |
| [Python interfaces](python/README.md) | Optional NumPy interfaces over native algorithms. |
| [C++ interfaces](cpp/README.md) | Header-only ownership, typed values, callbacks, and generated facades. C++17 minimum; C++20 also qualified. |
| [Julia interfaces](julia/DesignOptRsWrapper/README.md) | Native numerical calls, Julia arrays, scoped callbacks, and copied diagnostic evidence. |
| [Operation bridge](crates/designopt-bridge/README.md) | Shared native dispatch, typed values, and truthful result/error transport. |

Start with the [native tutorials and applications](crates/designopt-examples/README.md).
Each component owns its numerical tests and states its remaining limits.

## Learn Rust through the core crate

RBT means Rust Basics Teaching.
Separate `// RBT-` comment blocks explain language mechanisms at selected uses in `designopt-core`.
Mathematical and public interface documentation stays separate.
Follow the [ordered core roadmap](crates/designopt-core/README.md#rust-basics-teaching-path):

1. Read the crate map, typed errors, records, ownership, borrows, and local variables.
2. Follow sample lists, optional evidence, and pattern matching.
3. Read traits, generic callbacks, trait objects, and stored lifetimes.
4. Inspect shadowing, slices, fixed arrays, tests, documentation, and compile-time features.

Each stop names an existing symbol. Each language lesson appears at one selected use.
The teaching comments stay inside the core crate and preserve its numerical steps.
Continue with the [Python guide](python/README.md), [operation bridge](crates/designopt-bridge/README.md),
[C++ guide](cpp/README.md), or [Julia guide](julia/DesignOptRsWrapper/README.md) after the core path.

## Use C++ or Julia

Build the shared native library with `cargo build --release -p designopt-capi` from `designoptrs`.
The [C++ guide](cpp/README.md) shows CMake configuration and native callback examples.
The [Julia guide](julia/DesignOptRsWrapper/README.md) shows local package setup and shared-library selection.
Both expose core numerics, point optimization, regions, solution-space workflows, surrogate models, and truss analysis.
Their scope excludes scientific file/table IO, application workflows, plotting, and X-Ray.

Calls retain native defaults, work limits, optional histories, and feasibility evidence.
A successful foreign call does not imply a successful optimization.
Read the result's `success`, `status`, `solver_status`, and optional `feasible` fields.
The foreign interfaces copy host arrays and require object/callback use on their creating thread.
These checks protect native state and add boundary cost.
See [local qualification](qualification.md#foreign-rust-qualification) for separate Rust, C++, and Julia checks.

## Use the Rust libraries

Add the numerical crates you need as path dependencies in another Rust project.
Set each path to the corresponding folder in your local copy:

```toml
[dependencies]
designopt-core = { path = "../designopt/designoptrs/crates/designopt-core" }
designopt-point = { path = "../designopt/designoptrs/crates/designopt-point" }
ndarray = "0.17"
```

The [bounded quadratic example](crates/designopt-point/examples/bounded_quadratic.rs)
shows a complete native objective, analytic gradient, progress callback, and result inspection.
Run it from the repository root:

```shell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-point --example bounded_quadratic
```

Python is optional. These path dependencies do not enable the Python extension or desktop interface.
Crate archives and local builds do not establish registry publication readiness.

## Native conventions

Design and response matrices store one sample per row.
Numerical values use `f64`, Rust's double-precision floating-point type.
Shared `DesignBox` and evaluation records check dimensions and invalid data at boundaries.
`DesignBox` provides finite sampling geometry. Point methods that accept `PointBounds` also permit outward infinite endpoints.
Methods that require a finite sampling box still reject unbounded geometry.
Mutable callback traits support counters, caches, and external models without universal thread requirements.

`Result::Ok` means that a method returned an outcome. It does not imply convergence or feasibility.
Inspect the method's termination, physical feasibility, and certificate fields before using its design.
Unavailable data uses `Option`, whose missing value is `None`.
Documented infinity and NaN signals retain their numerical meanings.
Finite samples provide evidence. They do not prove requirements throughout a continuous design region.

Choice names follow one rule, the choice-name rule of `designopt_core::choice_names`, which DesignOptPy applies too.
A choice option takes one name from a fixed set: a solver, a sampler, a metric, a plot style, a file format, and so on.
A user-supplied name matches a valid name when both are equal after this normalization: the ASCII letters `A` to `Z` become `a` to `z`, and `_` reads as `-`.
No other character changes: spaces are not trimmed, no character is removed, and letters outside ASCII keep their case.
So `"Two_Point"` names `"two-point"`, but `" two-point"` and `"twopoint"` name nothing.
Every `from_name` function and every binding argument parser (Python, and the bridge for C, C++, and Julia) applies the rule and returns the canonical name.
Records, logs, result files, `Display` text, and error messages show the canonical name, and an error for an unknown name lists the canonical names.
User-written configuration JSON, such as an X-Ray configuration, reads its choice values under the rule (`designopt_core::choice_deserialize!`); its field names stay exact, and written files keep the canonical names.
A compile-time check rejects a choice set with two names of one normalized text (`designopt_core::assert_choice_names!` and `designopt_core::choice!`).
Column and field names of data files and workbooks, option keys, file paths, free-text labels, and Matplotlib marker and line-style codes, which distinguish letter case, are not choice names.

Stochastic methods receive explicit generators or seeds.
Native ChaCha8 seeds do not produce NumPy's samples.
History and retained-array controls do not change actual work counts.
Point evaluation budgets count actual objective and constraint rows. Callback batches remain separate from rows.
Each real constrained endpoint admits its objective first, then its combined constraint callback.
Complete numerical stencil batches reserve each channel separately, in that order.
Late constraint denial preserves invoked objective work and the prior accepted observation.
Final feasibility can be unavailable when qualification work is denied; inspect `solver_status` and qualified status together.
Completed physical infeasibility changes nominal convergence or optimality to `Infeasible` in both status fields.
Budget denial preserves the nominal solver status and prevents success.
Reduced searches can change selected geometry or solution quality. Their options state this tradeoff.
Native solver selection (`designopt_point::workflow::solve`) and mapped quantity-of-interest and performance-score workflows exist in `designopt-point`.

Library crates print nothing. They write progress records through the `log` crate facade.
SSO runs write `Info` once per iteration, `Debug` for the label counts, and `Warn` for rollbacks, sampling limits,
and a run without an acceptable sample. Cross-validation writes `Info` before each model fit.
Learning loops write `Info` at the start and the end of each round, with stage times, and `Warn` for a skipped round
and for a round without a novel design.
A record has a level and a target, the module path of its source, for example `designopt_sso::workflow`.
No library installs a logger and no algorithm has a logging option. Without a backend, a record costs a level comparison.
An application installs one backend with `log::set_logger` and sets the threshold with `log::set_max_level`.
The lessons of `designopt-examples` install their run logger, with the default threshold `Warn`.
The records change no result, count, or seeded draw. Result records and progress callbacks stay the interface for programs.
The DesignOptPy `ConsoleLogging` class names seven thresholds. They map to the two ecosystems as follows:

| Threshold name | Shown records | DesignOptPy `logging` threshold | `log::LevelFilter` |
| --- | --- | --- | --- |
| ALL, TRACE | debug, info, warn | `logging.DEBUG - 5` | `Trace` |
| DEBUG | debug, info, warn | `logging.DEBUG` | `Debug` |
| INFO | info, warn | `logging.INFO` | `Info` |
| WARN | warn | `logging.WARNING` | `Warn` |
| ERROR | none (no library writes an error record) | `logging.ERROR` | `Error` |
| OFF | none | `"off"` or `None` (SSO `logging_level`) | `Off` |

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
Read [CONTRIBUTING.md](CONTRIBUTING.md) before a port: it explains how a confirmed DesignOptPy behavior moves to DesignOptRs.
Qualification results belong under the repository's ignored `.artifacts` directory.
The native examples need no Python environment. The X-Ray desktop interface is an explicit optional feature.

## Python interfaces

Use [the optional package guide](python/README.md) to build a wheel with maturin.
Import the package as `designoptrs`. Numerical crates do not load Python.
The extension preserves copied inputs, callback exceptions, and missing diagnostic values.
It is independent of a DesignOptPy installation.
