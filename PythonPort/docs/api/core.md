# Core API

## Core

::: designopt.core
    options:
      show_root_heading: true
      members_order: source

## Core arrays

Shared array aliases and coercion helpers, importable directly from
`designopt.core.arrays`. The reusable `snapshot_value` helper is also exported
from the `designopt.core` package root.

::: designopt.core.arrays
    options:
      show_root_heading: true
      members_order: source

## Core protocols

Structural protocols implemented by evaluators and mappings across every
package. The facade exposes the same protocol definitions as their owning
modules. Input batches are positional-only; functional-design consumers use
`FunctionalDesignMapping` rather than the numeric `BottomUpMapping` contract.

::: designopt.core.protocols
    options:
      show_root_heading: true
      members_order: source

### Functional design batches

`designopt.core.FunctionalDesignBatch` is a sequence of design rows. Each row
is a tuple containing one real-valued interpolation callable per functional
variable, rather than a row of numeric variable values. A callable accepts
its evaluation coordinates and returns a floating-point array.
`ContinuousVariableMapping` constructs these functional designs from nodal
values; a `FunctionalDesignMapping` consumer evaluates the batch through
`response(batch)`, with the batch supplied positionally.

::: designopt.core.mapping.FunctionalDesignBatch
    options:
      show_root_heading: true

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

## Scalar design-space grids

Structured grids use one explicit callback role and sample-major channel validation.

::: designopt.core.grid
    options:
      show_root_heading: true
      members_order: source

## Core I/O

Spreadsheet-value parsing, run archiving, console logging, and workbook model
data, used by the solution-space, surrogate, and X-Ray packages.

::: designopt.core.io
    options:
      show_root_heading: true
      members_order: source

## Numerical differentiation

Finite-difference derivatives with explicit native stencil and shape contracts.
See [core numerical controls](../core-numerics.md) for scale, resource,
distance, grid and explicit geometry examples.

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

`save_figure`, `save_print_figure`, and `save_gif_video_3d_azimuth_rotation`
render the whole requested output set before replacing destinations. Existing
regular files are backed up before replacement; a handled rendering or commit
failure restores prior bytes and removes newly created destinations. The
shared `designopt.core.io.staged_output_files` context manager provides the
same contract for other owned file outputs. It rejects overlapping paths,
directories and symbolic-link destinations. If filesystem recovery itself
fails, an exception group identifies retained backups for manual recovery.
This does not provide process-crash recovery, reader isolation or locks;
archive hierarchies retain their separate archive transaction protocol.
Caller-supplied figures remain open, and rotation export restores the original
camera view. Native `savefig_options` override the basic export defaults,
including DPI.

Circle, ellipse, sphere and ellipsoid plotters accept `resource_policy`.
`maximum_samples` limits generated vertices or surface grid cells, and
`maximum_memory_estimate_bytes` limits conservative owned NumPy allocation
estimates before construction. The default surface grid therefore fits both
limits; large trusted requests use an explicitly larger `ResourceBudgetPolicy`.
`colormap_viridis` and `colormap_cmocean` apply the same limits to returned
level counts and resampling arrays. GIF rotation export budgets predictable
retained frame bytes before capture. These estimates exclude Matplotlib
artists/renderers, interpolator internals, encoder/subprocess allocations,
and user option payloads; they are not whole-process memory limits.

Paul Tol's nightfall and iridescent intermediate colors follow his
[Figure 14 and Figure 20 definitions](https://sronpersonalpages.nl/~pault/).
Palette values have one authoritative hexadecimal representation, converted
to normalized RGB rows by the public palette function.

::: designopt.core.plotting
    options:
      show_root_heading: true
      members_order: source

