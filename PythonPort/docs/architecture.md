# Architecture

Shared work limits use immutable `designopt.core.ResourceBudgetPolicy` fields.
Immutable fields cannot be changed after construction. A budget is the maximum work or memory permitted for one operation.
A contract specifies input and result rules. Generated artifacts are reports, package archives, and other output files.
Each subsystem adapts only its own fields into a narrowly scoped policy.
There is no mutable process-wide budget.
File readers and work planners validate the effective policy before allocating large arrays or buffers.
Run archives can retain the policy and exact work estimates as JavaScript Object Notation (JSON) evidence.
Keeping budgets with each operation prevents unrelated operations from changing one another's limits.

## Workspace layout

The root project is the `designopt` umbrella and shared development workspace.
A workspace manages related projects together. The umbrella installs their distributions, the separately installable projects.
A wheel is an installable Python archive. Extras are optional dependency groups.
Library projects live under `packages/designopt-*/`, and the X-Ray application
lives under `apps/designopt-xray/`. Each component has its own `pyproject.toml`,
`src/designopt/<component>/`, `tests/`, licenses, README, and changelog.

The umbrella wheel contains metadata only. It depends on all five libraries,
X-Ray, and all core extras. Each other wheel owns exactly one import subtree;
its source archive also includes its own tests and release metadata. Workspace
documentation, development tooling, examples, and generated artifacts remain outside them.

The shared namespace follows Python Enhancement Proposal (PEP) 420 and has no `designopt/__init__.py`.
This lets component wheels coexist without overwriting one another's files.
The namespace is their shared import-name prefix, `designopt`.

## Dependency boundaries

Core owns shared protocols and foundations.
A protocol specifies methods and attributes an accepted object must provide.
Structural typing accepts a matching interface without requiring inheritance from a particular implementation.
Point optimization, surrogates, solution-space optimization (SSO), and truss analysis depend on core without importing one another.
The application uses core and the reusable X-Ray engine from SSO.
No library depends on the umbrella.

```text
                 +-- point
                 +-- surrogate
core ------------+-- sso -- xray app
                 +-- truss

designopt umbrella installs every component above
```

Arrows point from a dependency toward its consumer.
Import-linter checks these rules.
Isolated package sessions install each project's declared local dependencies, including their dependencies.
Shared version ranges permit compatible independent releases.
The workspace lock records one tested development combination of exact dependency versions.

## Ownership rules

- Shared evaluation and mapping contracts belong in `designopt.core`.
- Benchmark objective functions belong in `designopt.point.benchmarks`;
  benchmark studies belong in `examples/`.
- Product-family design remains in `designopt.sso.family`.
- Parametric truss models belong in `designopt.truss.models`.
- X-Ray state, parsing, and computation belong in `designopt.sso.xray`;
  interactive controls belong in `designopt.xray`.
- No library module imports examples, development tooling, documentation, or an app.

Code should cross boundaries through public `designopt.*` imports. Each
component owns tests under `packages/designopt-<component>/tests`. Tests that
exercise contracts across several components live in the workspace `tests/`
directory. One command still runs the complete family.

## Why X-Ray remains an app

The X-Ray frontend provides an executable user interface (UI).
Its `apps/` location lets it own an entry point, application dependencies, and an independent release schedule.
An entry point connects an installed command name to its Python function. The engine performs the underlying calculations.
Separating the engine from the UI lets future frontends reuse the computation without moving or copying it.

## Version ownership

Every distribution owns its own version and changelog. A component release
updates only that component. Release the umbrella when its dependency ranges
or metadata need to change; compatible component fixes need no umbrella version increase.
Package preparation reads versions from each owning `pyproject.toml`.
Candidate packaging generates the citation version from the umbrella metadata.
Authored citation text remains separate from that repeated version field.
