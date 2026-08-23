# Architecture

## Workspace layout

The workspace root is development-only and is never published. Each directory
under `packages/` is an independently versioned Hatchling distribution with
its own tests, package metadata, license, notice, README, and changelog.

```text
PythonPort/
├── pyproject.toml             uv workspace and shared quality configuration
├── uv.lock
├── packages/
│   ├── designopt-core/        src/designopt/core
│   ├── designopt/             metadata-only umbrella distribution
│   ├── designopt-point/       src/designopt/point
│   ├── designopt-surrogate/   src/designopt/surrogate
│   ├── designopt-sso/         src/designopt/sso
│   └── designopt-truss/       src/designopt/truss
├── apps/designopt-xray/       interactive shell; engine remains in SSO
├── examples/                  separately packaged workspace member
└── docs/                      whole-family documentation
```

There is deliberately no `designopt/__init__.py`. That makes `designopt` a
PEP 420 namespace which can be assembled from separately installed wheels.
The `designopt` umbrella wheel is also deliberately code-free: its dependency
metadata installs every component without taking ownership of the namespace.

## Dependency direction

`designopt-core` owns shared protocols and foundations. Point optimization,
surrogates, SSO, and truss analysis all depend only on core. The application
depends on the reusable SSO X-Ray engine.

```text
core ──► point
  ├────► surrogate
  ├────► sso ──► xray app
  └────► truss
```

Arrows mean “is required by.” Import-linter contracts enforce the inverse
import rules. Cross-package integration tests live with the examples;
package tests remain independently runnable with only declared dependencies.

## Ownership rules

- Shared evaluation and mapping contracts belong in `designopt.core`.
- Benchmark objective functions belong in `designopt.point.benchmarks`;
  benchmark studies belong in `examples/`.
- Product-family design remains the `designopt.sso.family` subpackage.
- Parametric truss models are library functionality in `designopt.truss.models`.
- The X-Ray state model, parser, and computation engine live in
  `designopt.sso.xray`; interactive controls live in `designopt.xray`.
- No library imports examples, policy tooling, documentation, or an app.

The current Matplotlib X-Ray frontend is retained because it was already
implemented. Its isolation allows a later frontend replacement without moving
or duplicating computation.

## Split readiness

Package boundaries are distribution boundaries today. A future repository
split therefore consists of history filtering plus replacing a workspace
dependency with a released or Git dependency. It does not require moving
source, tests, metadata, or licenses.

## Version ownership

The seven publishable distributions are independently versioned. A change to
`designopt-core` therefore increments only `designopt-core`; it does not force
new versions of `designopt-point`, `designopt-sso`, or the other projects. A
dependent project needs a new release only when its own code or declared
compatibility range changes.

The umbrella is versioned independently too. Its dependency lower bounds are
a tested snapshot of the component versions making up that whole-family
release. `CITATION.cff` follows the umbrella version, while the development-only
workspace version has no publication meaning.
