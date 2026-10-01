# Core API

## Core

::: designopt.core
    options:
      show_root_heading: true
      members_order: source

## Core arrays

Shared array aliases and coercion helpers, importable directly from
`designopt.core.arrays` (not re-exported from the `designopt.core` package
root).

::: designopt.core.arrays
    options:
      show_root_heading: true
      members_order: source

## Core protocols

Structural protocols implemented by evaluators and mappings across every
package; kept separate from the concrete `designopt.core` implementations of
the same-named classes.

::: designopt.core.protocols
    options:
      show_root_heading: true
      members_order: source

## Core sampling

Design-of-experiments generators shared by every package that needs sample
designs: full factorial, Latin hypercube, random, and hit-and-run.

::: designopt.core.sampling
    options:
      show_root_heading: true
      members_order: source

## Core validation

Design array and label predicates used by evaluators, mappings, and the
solution-space packages.

::: designopt.core.validation
    options:
      show_root_heading: true
      members_order: source

## Core geometry

Boxes, convex hulls, ellipsoids, and design-space region primitives, used by
`designopt.sso` for candidate spaces and by the README's first example.

::: designopt.core.geometry
    options:
      show_root_heading: true
      members_order: source

`designopt.core.geometry.convex_hull` also defines a `convex_hull()` function,
which shares its name with the submodule that defines it; document it
explicitly by its full module path so mkdocstrings does not resolve the name
to the submodule instead:

::: designopt.core.geometry.convex_hull.convex_hull
    options:
      show_root_heading: true

## Core I/O

Spreadsheet-value parsing, run archiving, console logging, and workbook model
data, used by the solution-space, surrogate, and X-Ray packages.

::: designopt.core.io
    options:
      show_root_heading: true
      members_order: source

## Numerical differentiation

Finite-difference derivatives with explicit native stencil and shape contracts.

::: designopt.core.numdiff
    options:
      show_root_heading: true
      members_order: source

## Numerical integration

Time integration routines and their retained solution records.

::: designopt.core.integrate
    options:
      show_root_heading: true
      members_order: source

## Signal analysis

Sampling-frequency-aware signal transforms and analysis helpers.

::: designopt.core.signal
    options:
      show_root_heading: true
      members_order: source

## Resource policies

Operation-specific allocation, retention, and input-preflight limits.

::: designopt.core.resources
    options:
      show_root_heading: true
      members_order: source

## Core metrics

Classification metrics shared by the surrogate and solution-space packages.

::: designopt.core.metrics
    options:
      show_root_heading: true
      members_order: source

## Core plotting

Matplotlib colors, figure export, and geometry-plotting primitives shared
across the DesignOpt family.

::: designopt.core.plotting
    options:
      show_root_heading: true
      members_order: source

