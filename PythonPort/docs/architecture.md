# Architecture

Cross-cutting work limits use the immutable `designopt.core.ResourceBudgetPolicy`
vocabulary. Subsystems adapt only the fields they own into narrow compatibility
policies; there is no mutable process-wide budget. File readers and work planners
validate the effective policy before broad allocation, and run archives can
retain both the policy and exact work estimates as JSON evidence.

## Workspace layout

The root project is the `designopt` umbrella and shared development workspace.
Library projects live under `packages/designopt-*/`, and the X-Ray application
lives under `apps/designopt-xray/`. Each component has its own `pyproject.toml`,
`src/designopt/<component>/`, `tests/`, licenses, README, and changelog.

The umbrella wheel contains metadata only. It depends on all five libraries,
X-Ray, and all core extras. Each other wheel owns exactly one import subtree;
its source archive also includes its own tests and release metadata. Workspace
docs, policy tooling, examples, and generated artifacts remain outside them.

There is no `designopt/__init__.py`. The shared PEP 420 namespace allows the
component wheels to coexist without overwriting one another's files.

## Dependency boundaries

Core owns shared protocols and foundations. Point optimization, surrogates,
SSO, and truss analysis use core but do not import one another. The app uses
core and the reusable X-Ray engine from SSO. No library depends on the umbrella.

```text
                 +-- point
                 +-- surrogate
core ------------+-- sso -- xray app
                 +-- truss

designopt umbrella installs every component above
```

Arrows point from a dependency toward its consumer. Import-linter enforces
these rules, and isolated package sessions install only each project's declared
local dependency closure. Shared dependency ranges permit compatible independent
releases; the workspace lock records one tested combination for development.

## Ownership rules

- Shared evaluation and mapping contracts belong in `designopt.core`.
- Benchmark objective functions belong in `designopt.point.benchmarks`;
  benchmark studies belong in `examples/`.
- Product-family design remains in `designopt.sso.family`.
- Parametric truss models belong in `designopt.truss.models`.
- X-Ray state, parsing, and computation belong in `designopt.sso.xray`;
  interactive controls belong in `designopt.xray`.
- No library module imports examples, policy tooling, documentation, or an app.

Code should cross boundaries through public `designopt.*` imports. Each
component owns tests under `packages/designopt-<component>/tests`. Tests that
exercise contracts across several components live in the workspace `tests/`
directory. One command still runs the complete family.

## Why X-Ray remains an app

The X-Ray frontend is an executable user interface rather than a reusable
optimization domain. Keeping it under `apps/` lets it have an entry point,
application-specific dependencies, and an independent release cadence. The
engine/UI split also permits another frontend later without moving or
duplicating the underlying computation.

## Version ownership

Every distribution owns its own version and changelog. A component release
updates only that component. Release the umbrella when its dependency ranges
or metadata need to change; compatible component patches need no umbrella bump.
The root `CITATION.cff` follows the umbrella version.
