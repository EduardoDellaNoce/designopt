# designopt-bridge

`designopt-bridge` exposes the native DesignOptRs workflows as named operations on typed values.
It lets a host language call the numerical crates without a Rust type for every function.
The C++ and Julia interfaces use it through [`designopt-capi`](../designopt-capi/README.md), so neither needs Python.
The bridge is safe Rust. It binds arguments and keeps result signals, and it holds no numerical method of its own.

## Install

```shell
cargo add designopt-bridge
```

Most users reach the bridge through the [C++ guide](../../cpp/README.md) or the
[Julia guide](../../julia/DesignOptRsWrapper/README.md). Rust users call the numerical crates directly.

## Call an operation

`Registry::standard()` registers every operation and class. `Registry::describe()` returns their names, parameters,
defaults, methods, and documentation, computed from the registrations. The `designopt-describe` program of
`designopt-capi` prints this description as JSON without running a numerical method:

```shell
cargo run -p designopt-capi --bin designopt-describe
```

A call passes one record with a `positional` list and a `keywords` record, as in a Python call.
Unknown options and wrong types fail explicitly. A factory-only class has no public constructor; use its qualified
operation, such as `CandidateRegion.fit_box` or `WorkflowClassifier.from_fitted`.

## Operation families

| Family | Native workflows |
| --- | --- |
| Core | Checked arrays, boxes, geometry, measures, distances, mappings, sampling, derivatives, filters, and integration |
| Point | Local, population, constrained, Bayesian, linear and quadratic, least-squares, and multiobjective optimization; `solve` |
| Regions and SSO | Region lifecycles, custom providers, box and component solution space optimization (SSO), evaluators, product families, and numerical batch studies |
| Surrogates | Regression, classification, uncertainty, validation, selection, acquisition functions, sampling, and learning |
| Truss | Sparse analysis, prepared geometry, parametric batches, and truss definitions |

Plotting, X-Ray, application models, and file input and output are not in the bridge.
Rust and Python reach them directly.

## Contracts

| Topic | Where it is documented |
| --- | --- |
| Values: copies, NaN and None, choice names, plain metadata trees | Module `value` |
| Host callbacks: scopes, threads, denied probes, vectorized batches, providers | Module `host` |
| Failures and typed error evidence | Module `error` |
| Owner-thread object access | Module `object` |
| Argument binding | Module `args` |

Build the documentation with `cargo doc -p designopt-bridge --open`.
Run the separate foreign lanes in [CONTRIBUTING.md](../../CONTRIBUTING.md#foreign-rust-qualification).
Rust tests do not replace the C++ compiler tests or the Julia package tests.
