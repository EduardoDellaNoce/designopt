# DesignOptRs

DesignOptRs is the Rust implementation of DesignOpt, a library for engineering design optimization.
It implements the methods of DesignOptPy, the Python reference implementation, as native code:

- **Native speed, no Python runtime.** The numerical crates are plain Rust.
- **Use from four languages.** Rust crates, a Python package (`designoptrs`), and Julia and C++17 interfaces over one C interface.
- **The same transparency.** Solvers return their iteration records, counts, and timings, and progress callbacks
  see every step. The plotting crate draws native SVG figures and animations.

The [repository README](../README.md) explains why DesignOpt shows inside its optimizers and why it finds solution spaces.

## Install

| Language | Install | Guide |
| --- | --- | --- |
| Rust | `cargo add designopt-point` (and the other `designopt-*` crates you need) | [Components](#components) |
| Python | `pip install designoptrs` | [Python guide](python/README.md) |
| C++ | Build `designopt-capi`, then use CMake | [C++ guide](cpp/README.md) |
| Julia | Build `designopt-capi`, then load `DesignOptRsWrapper` | [Julia guide](julia/DesignOptRsWrapper/README.md) |

## A first native run

[`bounded_quadratic.rs`](crates/designopt-point/examples/bounded_quadratic.rs) minimizes a quadratic with
limited-memory BFGS. Its progress callback prints each step, and it prints the status, feasibility, counts, and time at the end.
From the repository root:

```shell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-point --example bounded_quadratic
```

Choose a lesson in [Rust](examples/README.md), [Python](python/examples/README.md),
[Julia](julia/DesignOptRsWrapper/examples/README.md) or [C++](cpp/examples/README.md).
Start with samples and requirements. Then search for a box or optimize a single design.

## Components

| Crate | Content |
| --- | --- |
| [`designopt-core`](crates/designopt-core/README.md) | Boxes, requirements, mappings, sampling, differentiation, integration, filtering, and geometry |
| [`designopt-point`](crates/designopt-point/README.md) | Local, population, constrained, Bayesian, linear and quadratic, least-squares, and multiobjective solvers |
| [`designopt-mdo`](crates/designopt-mdo/README.md) | Monolithic and distributed multidisciplinary design optimization (Rust workspace only) |
| [`designopt-sso`](crates/designopt-sso/README.md) | Box and component solution spaces, product families, and batch studies |
| [`designopt-regions`](crates/designopt-regions/README.md) | Candidate region geometry and sampling |
| [`designopt-surrogate`](crates/designopt-surrogate/README.md) | Surrogate models, validation, and active learning |
| [`designopt-truss`](crates/designopt-truss/README.md) | Sparse truss analysis and parametric models |
| [`designopt-io`](crates/designopt-io/README.md) | Run archives, numerical arrays, comma-separated values (CSV), and workbook tables |
| [`designopt-plotting`](crates/designopt-plotting/README.md) | SVG figures, progress views, and GIF export |
| [`designopt-xray`](crates/designopt-xray/README.md) | Box X-Ray engine, and an optional native desktop interface |
| [`designopt-bridge`](crates/designopt-bridge/README.md), [`designopt-capi`](crates/designopt-capi/README.md) | The typed operation bridge and the C interface behind Julia and C++ |

Plotting, X-Ray, and file input and output are available from Rust and Python only.

### Why region geometry has its own crate

Keeping geometry in `designopt-regions` lets other applications use the same region operations as the search algorithms in `designopt-sso`.
Some operations use linear programming from `designopt-point` to test whether a point lies inside a convex hull.
Moving these operations into `designopt-core` would create a dependency cycle because `designopt-point` already depends on `designopt-core`.

## Conventions

- Design and response matrices hold one sample per row, as `f64`.
- `Ok(result)` means that a method returned an outcome, not that it converged or found a feasible design.
  Check the status and feasibility fields of the result before you use its design.
- Unavailable data is `None`.
- Stochastic methods take an explicit seed or generator. The native ChaCha8 generator gives different samples than NumPy.
- Choice names, such as solver names, ignore ASCII letter case and read `_` as `-`.
  `designopt_core::choice_names` defines the rule.
- Libraries print nothing. They write progress records through the [`log`](https://docs.rs/log) facade.
  Install a logger in your application to see them.

## Learn Rust through the core crate

`designopt-core` carries teaching comments that start with `// RBT-` (Rust Basics Teaching).
They explain the Rust language mechanisms at real uses: ownership, borrows, traits, generics, and lifetimes.
Follow the [teaching path](crates/designopt-core/README.md#rust-basics-teaching-path).

## Development

Read [CONTRIBUTING.md](CONTRIBUTING.md). It covers the local checks, the port of a DesignOptPy behavior, and releases.

The Sobol sampler embeds the [Joe–Kuo direction numbers](crates/designopt-core/src/_sobol/LICENSE.txt).
Include their license with binaries that contain the table.

DesignOptRs is licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
