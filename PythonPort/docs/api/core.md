# Core application programming interface (API)

## Core

::: designopt.core
    options:
      show_root_heading: true
      members_order: source

## Core arrays

Import shared array aliases and conversion helpers from `designopt.core.arrays`.
A type alias is a reusable name for an expected array type.
The `designopt.core` package root also exports the reusable `snapshot_value` helper.

::: designopt.core.arrays
    options:
      show_root_heading: true
      members_order: source

## Core protocols

Evaluators and mappings across all packages implement these structural protocols.
A protocol specifies required methods and attributes without requiring inheritance from one class.
Accepting objects by their matching interface is structural typing.
The public module exposes definitions from their implementation modules.
Input batches are positional-only: pass the batch directly, without its parameter name.
Functional-design consumers use `FunctionalDesignMapping` rather than the numeric `BottomUpMapping` contract.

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

Design array and label checks used by evaluators, mappings, and the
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
A callback is a supplied function. Sample-major arrays have one design per row; channels are returned response groups.

::: designopt.core.grid
    options:
      show_root_heading: true
      members_order: source

## Core input and output (I/O)

Spreadsheet-value parsing, run archiving, console logging, and workbook model
data, used by the solution-space, surrogate, and X-Ray packages.

::: designopt.core.io
    options:
      show_root_heading: true
      members_order: source

## Numerical differentiation

Finite-difference derivatives with explicit Python stencil and shape rules.
A stencil specifies the offset points and weights used to estimate derivatives.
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

Limits on memory allocation, retained data, and planned input work, checked before the operation starts.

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

`save_figure`, `save_print_figure`, and `save_gif_video_3d_azimuth_rotation` render the complete requested output set before replacing destinations.
Existing regular files are backed up first.
If rendering or the final file replacement fails and the failure is handled, restore prior bytes and remove newly created destinations.
The shared `designopt.core.io.staged_output_files` context manager gives other owned file outputs the same contract.
A context manager controls setup and cleanup for a Python `with` block.
Owned outputs are files created or replaced by that operation; its contract defines replacement and recovery behavior.
It rejects overlapping paths, directories, and symbolic-link destinations.
If filesystem recovery fails, an exception group identifies retained backups for manual recovery.
The contract does not provide process-crash recovery, reader isolation, or locks.
Archive hierarchies use their separate transaction protocol.
Caller-supplied figures remain open.
Rotation export restores the original camera view.
Matplotlib's `savefig_options` override basic export defaults, including dots per inch (DPI).

Circle, ellipse, sphere and ellipsoid plotters accept `resource_policy`.
`maximum_samples` limits generated vertices or surface grid cells, and
`maximum_memory_estimate_bytes` limits conservative owned NumPy allocation
estimates before construction. The default surface grid therefore fits both
limits; large trusted requests use an explicitly larger `ResourceBudgetPolicy`.
`colormap_viridis` and `colormap_cmocean` apply the same limits to returned
level counts and resampling arrays. GIF rotation export budgets predictable
retained frame bytes before capture. These estimates exclude Matplotlib
artists/renderers, interpolator internals, encoder/subprocess allocations,
and user-supplied option data; they are not whole-process memory limits.
Artists are Matplotlib drawing objects. Renderers and encoders turn them into images or video files.

Paul Tol's nightfall and iridescent intermediate colors follow his
[Figure 14 and Figure 20 definitions](https://sronpersonalpages.nl/~pault/).
Palette values use one authoritative hexadecimal representation.
The public palette function converts it to normalized red, green, and blue (RGB) rows.

::: designopt.core.plotting
    options:
      show_root_heading: true
      members_order: source

