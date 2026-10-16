# Core application programming interface (API)

Read the [`designopt.core` reference](modules/designopt/core.md) for signatures and source docstrings.
Use the [source module index](modules/index.md) to find individual implementation modules.
The sections below explain domain behavior and its mechanisms.

## Core arrays

Import shared array aliases and conversion helpers from `designopt.core.arrays`.
A type alias is a reusable name for an expected array type.
The `designopt.core` package root also exports the reusable `snapshot_value` helper.

## Core protocols

Evaluators and mappings across all packages implement these structural protocols.
A protocol specifies required methods and attributes without requiring inheritance from one class.
Accepting objects by their matching interface is structural typing.
`designopt.core` exports them from their implementation modules, `designopt.core.evaluation` and `designopt.core.mapping`.
`DesignEvaluator` is runtime-checkable; `isinstance` checks only that an object has an `evaluate` attribute.
`coerce_evaluation` and `coerce_mapping_result` convert evaluator and mapping results for every package.
Input batches are positional-only: pass the batch directly, without its parameter name.
Functional-design consumers use `FunctionalDesignMapping` rather than the numeric `BottomUpMapping` contract.

### Functional design batches

`designopt.core.FunctionalDesignBatch` is a sequence of design rows. Each row
is a tuple containing one real-valued interpolation callable per functional
variable, rather than a row of numeric variable values. A callable accepts
its evaluation coordinates and returns a floating-point array.
`ContinuousVariableMapping` constructs these functional designs from nodal
values; a `FunctionalDesignMapping` consumer evaluates the batch through
`response(batch)`, with the batch supplied positionally.

## Core sampling

Design-of-experiments generators shared by every package that needs sample
designs: full factorial, Latin hypercube, random, and hit-and-run.

## Core validation

Design array and label checks used by evaluators, mappings, and the
solution space packages.

## Core geometry

Boxes, convex hulls, ellipsoids, and design-space region primitives, used by
`designopt.sso` for candidate spaces and by the README's first example.

## Scalar design-space grids

Structured grids use one explicit callback role and sample-major channel validation.
A callback is a supplied function. Sample-major arrays have one design per row; channels are returned response groups.

## Core input and output (I/O)

Spreadsheet-value parsing, run archiving, console logging, and workbook model
data, used by the solution space, surrogate, and X-Ray packages.

## Numerical differentiation

Finite-difference derivatives with explicit Python stencil and shape rules.
A stencil specifies the offset points and weights used to estimate derivatives.
See [core numerical controls](../core-numerics.md) for scale, resource,
distance, grid and explicit geometry examples.

## Numerical integration

Time integration routines and their retained solution records.

## Signal analysis

Sampling-frequency-aware signal transforms and analysis helpers.

## Resource policies

Limits on memory allocation, retained data, and planned input work, checked before the operation starts.

## Core metrics

Classification metrics shared by the surrogate and solution space packages.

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
After a failed export, `save_print_figure` restores figure size, background color, and properties selected through `figure_options`.
Supported graphical user interface (GUI) window movement can remain after export failure.
The exporter stores the selected property values for recovery but does not store the GUI window position.
Rotation export restores the original camera view.
Matplotlib's `savefig_options` override basic export defaults, including dots per inch (DPI).

Circle, ellipse, sphere and ellipsoid plotters accept `resource_policy`.
`maximum_samples` limits generated vertices or surface grid cells, and
`maximum_memory_estimate_bytes` limits conservative owned NumPy allocation
estimates before construction. The default surface grid therefore fits both
limits; large trusted requests use an explicitly larger `ResourceBudgetPolicy`.
`colormap_viridis` and `colormap_cmocean` apply the same limits to returned
level counts and resampling arrays. Graphics Interchange Format (GIF) rotation export budgets predictable
retained frame bytes before capture. These estimates exclude Matplotlib
artists/renderers, interpolator internals, encoder/subprocess allocations,
and user-supplied option data; they are not whole-process memory limits.
Artists are Matplotlib drawing objects. Renderers and encoders turn them into images or video files.

Palette functions return normalized red, green, and blue (RGB) rows with shape `(n_levels, 3)`.
With `number_levels=None`, Viridis and cmocean functions preserve their source table resolution.
An explicit level count requests resampling, with linear interpolation by default.
Other supported interpolation choices can change intermediate colors and require more work.
`colormap_cmocean(invert=True)` uses its dedicated inverted palette data.
Read the [color reference](modules/designopt/core/plotting/colors.md) for accepted interpolation options and palette families.

Paul Tol's nightfall and iridescent intermediate colors follow his
[Figure 14 and Figure 20 definitions](https://sronpersonalpages.nl/~pault/).
Palette values use one authoritative hexadecimal representation.
The public palette function converts it to normalized red, green, and blue (RGB) rows.
