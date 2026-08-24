# Architecture

Cross-cutting work limits use the immutable `designopt.core.ResourceBudgetPolicy`
vocabulary. Subsystems adapt only the fields they own into narrow compatibility
policies; there is no mutable process-wide budget. File readers and work planners
validate the effective policy before broad allocation, and run archives can
retain both the policy and exact work estimates as JSON evidence.

## Workspace layout

The workspace root is both the reusable `designopt` distribution root and the
shared development workspace. The interactive X-Ray shell is a second,
independently versioned application distribution under `apps/`.

```text
PythonPort/
├── pyproject.toml                 designopt metadata, workspace, and quality configuration
├── uv.lock                        generated development lockfile
├── src/designopt/
│   ├── core/
│   ├── point/
│   ├── surrogate/
│   ├── sso/
│   └── truss/
├── tests/                         tests grouped by the same five boundaries
├── apps/designopt-xray/           designopt.xray and its console command
├── examples/                      development member
└── docs/                          whole-project documentation
```

The library wheel contains all five reusable modules. There is deliberately no
`designopt/__init__.py`: `designopt` is a PEP 420 namespace, allowing the
separate app wheel to contribute `designopt.xray` without replacing or
modifying the library installation.

Artifact contents are narrower than the development workspace. The library
wheel contains `designopt.core`, `.point`, `.surrogate`, `.sso`, and `.truss`
plus its license metadata; its source distribution adds the library tests and
release metadata. The app wheel contains only `designopt.xray` plus its license
metadata; its source distribution adds the app tests and release metadata.
`docs/`, `examples/`, local artifacts, and the other project are not
folded into either source distribution. The pre-release package stage checks
these allowlists and tests the exact wheel and source-distribution bytes.

## Strong internal boundaries

Combining modules into one wheel changes deployment, not architecture. Core
owns shared protocols and foundations. Point optimization, surrogates, SSO,
and truss analysis may use core but must not import one another. The app uses
the reusable X-Ray engine from SSO.

```text
                 ┌─ point
                 ├─ surrogate
core ────────────├─ sso ── xray app
                 └─ truss
```

Arrows point from a dependency toward its consumer. Import-linter contracts
and repository quality tests enforce the corresponding forbidden imports.
The result is one simple installation for users while maintainers retain
clear ownership, cycle prevention, focused tests, and a plausible extraction
path if a real need for separate distributions appears later.

## Ownership rules

- Shared evaluation and mapping contracts belong in `designopt.core`.
- Benchmark objective functions belong in `designopt.point.benchmarks`;
  benchmark studies belong in `examples/`.
- Product-family design remains in `designopt.sso.family`.
- Parametric truss models belong in `designopt.truss.models`.
- X-Ray state, parsing, and computation belong in `designopt.sso.xray`;
  interactive controls belong in `designopt.xray`.
- No library module imports examples, policy tooling, documentation, or an app.

Code should cross boundaries through public `designopt.*` imports. Tests are
stored under matching `tests/core`, `tests/point`, `tests/surrogate`,
`tests/sso`, and `tests/truss` directories so ownership remains visible even
though one test command can run the entire library.

## Why X-Ray remains an app

The X-Ray frontend is an executable user interface rather than a reusable
optimization domain. Keeping it under `apps/` lets it have an entry point,
application-specific dependencies, and an independent release cadence. The
engine/UI split also permits another frontend later without moving or
duplicating the underlying computation.

## Version ownership

There are two version owners:

- `designopt` versions the complete reusable library. Any release may include
  changes in one or several of its five internal modules; they never have
  separate installed versions.
- `designopt-xray` versions the interactive application independently. It is
  released only when its code or declared compatibility needs to change.

This intentionally trades component-level releases for a much simpler user
model: one library constraint, one library compatibility surface, and no
coordination among five tightly related PyPI projects.
