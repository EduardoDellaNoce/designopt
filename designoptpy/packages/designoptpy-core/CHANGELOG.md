# Changelog

## Unreleased

First-release summary. No version of `designoptpy-core` has been released yet.
This distribution is the shared foundation of the DesignOptPy family. Import it through `designoptpy.core`.

- **Breaking:** the distribution is `designoptpy-core` and the import namespace is `designoptpy.core`. Before, they were
  `designopt-core` and `designopt.core`. No alias keeps the old names.
- **Breaking:** `convert_color_name_or_hexcode_to_rgb` resolves every color name through Matplotlib, which uses the
  Cascading Style Sheets (CSS) color table. The private table of 40 names is removed. Three names change color visibly:
  `green` becomes `(0, 0.502, 0)` instead of `(0, 1, 0)`, `brown` becomes `(0.647, 0.165, 0.165)` instead of `(0.6, 0.4, 0.2)`,
  and `salmon` becomes `(0.980, 0.502, 0.447)` instead of `(1, 0.55, 0.41)`. 28 other names, such as `orange` and `gray`,
  move by at most 0.005 per channel, because the table rounded the CSS values to two decimals. Use `lime` or `#00FF00` for full green.
  This also changes the X-Ray quantity colors that a workbook gives by name.
- **Breaking:** `ConsoleLogging.warn` and `ConsoleLogging.error` no longer accept a colon-delimited diagnostic identifier
  before the message, and `ConsoleLoggingError` no longer has the attribute that held that identifier. The first argument is always
  the format string, so a message such as `"time: %s"` is never read as an identifier.
- **Breaking:** `save_gif_video_3d_azimuth_rotation` takes `gif_options` instead of its former GIF option argument. The names are the exact
  Pillow GIF keywords: `loop` (an integer; 0 loops forever) and `duration` (milliseconds). The aliases `LoopCount` and
  `DelayTime`, the letter-case folding, and the infinite loop count are removed.
- **Breaking:** number tokens of the spreadsheet literal grammar use only ASCII digits and ASCII letter case, as in DesignOptRs.
  A token with other Unicode digits, such as `١٠٠`, is now text. Before, it was the number 100.
  The words `true`, `false`, `inf`, `infinity`, and `nan` also match in ASCII letter case only. Before, `inf` spelled with the
  dotless i (U+0131) raised `ValueError`, and `false` spelled with the long s (U+017F) gave `False`. Both are now text.
- **Breaking:** `color_palette_tum_lpl` and its institutional TUM/LPL color table are removed from `designoptpy.core.plotting`.
  Use `color_palette_ibm`, `color_palette_okabe_ito`, `color_palette_tol`, or explicit colors. No alias keeps the old name.
- The spreadsheet literal grammar is now described on its own terms as the DesignOptPy spreadsheet literal grammar.
- `ConvexPolytope`, `convex_hull`, `compute_convex_hull`, and `find_convex_hull_facet_normal_inside` report a hull measure above the float64 range as `+inf`, as `box_measure` does. Before, the polytope raised `ValueError` although its facets were valid; for example, the six-dimensional simplex with edges `1e60` has representable facets and the volume `1e360 / 720`. A negative or NaN measure still raises.
- Result-signal change: the inferred hull facet tolerance is `max(10, d + 2)` spacings of the local magnitude instead of 10, for `d`
  dimensions. It bounds the rounding error `gamma_(d+1)` of the facet projection, so a query exactly on a facet plane stays inside
  in every dimension. Labels with `d <= 8` do not change; for `d >= 9`, a query within the wider tolerance of a facet is now inside.
- `box_volumes` returns the plain sequential products when every partial product of every nonzero row is a finite normal number. These equal the binary split results bit for bit; other batches keep the binary split path. No value changes.

- Requirements and deficits: `measure_to_deficit` converts raw measures into normalized, weighted deficits.
  A nonpositive deficit satisfies a requirement. `deficit_to_label_score` returns labels and ranking scores.
  `score_good` names `geometric-mean` or `worst-case`, and `score_bad` names `euclidean-norm` or `worst-case`, compared exactly.
  `max` and letter-case variants are removed. None still selects the default rule.
- One result contract for every package: `DesignEvaluator`, `DesignEvaluation`, `MappingResult`,
  `coerce_evaluation`, and `coerce_mapping_result`.
- Mapping adapters: `CallableMapping`, `FixedVariableMapping`, `ContinuousVariableMapping` for functional variables,
  and `SurrogateMapping` with optional trusted ranges.
- Auxiliary mapping records are `CallableMappingMetadata` and `SurrogateMappingMetadata`.
  Their fields identify system-function metadata, physical feasibility-function metadata,
  performance-prediction metadata, and physical feasibility-prediction metadata.
  `DesignSpaceGridData.function_metadata` retains auxiliary grid-function metadata.
- Geometry (`designoptpy.core.geometry`): boxes, ellipsoids, and convex hulls with stated membership tolerances.
  Region search (`designoptpy.core.regions`): distance selection, boundary samples, nearest-neighbor paths, and ray line searches.
- Numerics: finite-difference gradients and Hessians (`numdiff`), fixed-step Runge-Kutta integration (`integrate`),
  low-pass filters and Spencer smoothing (`signal`), and binary classification metrics (`metrics`).
- Sampling (`designoptpy.core.sampling`): random, full-factorial, Latin-hypercube, and hit-and-run samplers.
  Each sampler takes an explicit `rng` and optional proposal or step budgets. `copy_generator` copies a generator with its seed sequence.
- Records and files: immutable result records, staged file output that restores prior files after a handled failure,
  `RunArchive` result folders, workbook readers, a spreadsheet literal parser, and `InputLimits` for untrusted files.
  `RunArchive.results_folder` selects a direct results parent without inserting a `RESULTS` directory.
- Plotting (`designoptpy.core.plotting`): figure export, color palettes, and marching-tetrahedra level sets.
  The functions format only the supplied figure or axes.
  A failed print export restores changed, readable, settable figure properties, including layout state.
  Tol palette tables keep each qualitative name beside its hexadecimal color value.
- Optional extras: `io` (OpenPyXL and defusedxml for Excel workbooks), `colors` (cmocean palettes), and `all`.
- Requirements: Python 3.12 to 3.14, NumPy, SciPy 1.12 or later, Matplotlib 3.11 or later, and Pillow.
- Limits: the supported numeric domain is ordinary engineering magnitudes in double precision.
  Runge-Kutta integration uses the supplied time intervals without adaptive error control.
  `derivative_with_low_pass_filter` names its initial interpolation degree `startup_polynomial_degree`.

The [README](README.md) states each contract, its theory, and its limits.

### Performance work from the audit of 2026-11-11

These entries come from the performance audit of 2026-11-11 and its update of 2026-11-13.

- `evaluate_samples` has a new keyword `executor` (a `concurrent.futures.Executor`, default `None`).
  Before, per-row evaluation (`vectorized=False`) always called the function once per row on the calling thread.
  With an executor, `executor.map` runs the per-row calls and returns the results in row order. `None` keeps the serial loop.
  The rows are independent, so a model that waits for an external program or releases the global interpreter lock gains from a pool.
  For 100 rows of a model that waits 2 ms, the evaluation took 299 ms serially and 74 ms with four threads.
  Tradeoff: the values equal the serial values only for a deterministic function without state between calls that is safe to call
  concurrently. A process pool needs a picklable function. After a failing row, later rows can already have run.
- `integrate_runge_kutta` has a new keyword `reuse_first_stage_outputs` (default `True`).
  Before, the auxiliary outputs always came from a separate pass that called the ODE function once more at every stored time.
  Now the output at each stored time except the last comes from the first stage call of the interval that starts there.
  That call already uses the values of the stored state, input row, and time, because every supported tableau has `c[0] = 0`
  and a zero first row of `A`.
  The reuse assumes a deterministic function that treats `-0.0` and `+0.0` alike and does not depend on the type of the time.
  For such a function, the outputs are bit-identical.
  Result-signal change: with `n` times and `s` stages, the callback count falls from `(n - 1) * s + n` to `(n - 1) * s + 1`.
  For 1001 times, forward Euler makes 1001 calls instead of 2001, and the fourth-order method makes 4001 instead of 5001.
  The time saved is the time of the calls left out, so a costly model function gains most.
  For other functions, the outputs can differ. A function that is not deterministic can return other values on another call.
  The first stage passes `y + 0.0` and `t + 0.0 * h`, so a stored `-0.0` in the state or the time arrives as `+0.0`.
  The time also arrives as a NumPy float instead of a Python float.
  A deterministic function that distinguishes signed zero (for example with `numpy.signbit`) or checks the time type
  can therefore return other auxiliary outputs.
  The call order also changes, and a nonreal output raises during the integration, before a later divergence error.
  Set `reuse_first_stage_outputs=False` for a function that can change between calls, distinguishes signed zero,
  or depends on the time type. It restores the separate pass.
- `FixedVariableMapping` is frozen. Before, a caller could reassign `mapping`, `n_dimension`, `fixed_indices`, or `fixed_values`
  after construction without a new check, and a later write into the caller's index or value array changed the mapping.
  Now a reassignment raises `dataclasses.FrozenInstanceError`, and the mapping stores read-only copies of the index and value vectors.
  Pickle and `copy` restore the mapping through its constructor, so a restored mapping also has read-only vectors and matching free indices.
  The free indices depend only on these fields, so the mapping computes them once at construction instead of twice per batch.
  `free_indices` still returns a new array. For a one-row batch, `expand` takes 8 us instead of 67 us.
  Results do not change. Create a new mapping to change the fixed variables.

- `designoptpy.core.plotting` resolves its public names on first access. Before, importing the package or any of its
  submodules, such as `designoptpy.core.plotting.colors`, imported the Matplotlib figure, axes, animation, and
  three-dimensional axes modules, and `colors` imported SciPy interpolation. Now each name loads only its defining submodule,
  and `colors` loads Matplotlib for a color name and SciPy for a resampled color map. The headless X-Ray engine
  (`import designoptpy.sso.xray`) imports no Matplotlib, and its import falls from about 1.7 s to 1.1 s on the development
  machine (`python -X importtime`). Tradeoff: an import error of Matplotlib or SciPy now appears at the first use of a name
  that needs it, not at import. Names and results do not change.
- `designoptpy.core`, `designoptpy.core.geometry`, and `designoptpy.core.regions` import SciPy inside the functions that use it:
  `convex_hull` imports Qhull, `is_in_convex_hull_linear_programming` imports `linprog`, the distance functions import
  `cdist`, and the default interpolator of `designoptpy.core.mapping` imports `PchipInterpolator`. Before, `import designoptpy.core`
  and `from designoptpy.core.geometry import Box` loaded `scipy.interpolate`, `scipy.optimize`, and `scipy.spatial`.
  Now they load no SciPy module, and the import falls from about 0.87 s to 0.20 s on the development machine
  (`python -X importtime`). Tradeoff: an import error of SciPy now appears at the first call of a function that needs it.
  Results do not change.
- New option `hull_vertices_only` (default `False`) of `is_in_convex_hull_linear_programming` and
  `ConvexPolytope.classify_linear_programming`. With it, each feasibility program uses only the vertices of the convex hull
  of the generators instead of every generator. The vertices describe the same convex set with fewer columns: 200 queries
  against 2000 generators in five dimensions take about 0.57 s instead of 2.0 s on the development machine. Tradeoff: the
  solver works on another program, so a query within the feasibility tolerance of the boundary can change its label, and an
  inconclusive status (NaN score) can appear or disappear. The free function then needs generators that span their ambient
  dimension, and it raises the `ValueError` of `convex_hull` otherwise. The default keeps every generator and its results.

- `region_limit_line_search` option `initial_state` (default `None`). With `None`, the search evaluates the criterion at
  the initial points, as before. With one Boolean per ray, it uses these states and makes no criterion call for the
  initial points. Reason: the two-ray surrogate samplers search the same starts twice and can predict each start once.
  The states must be the criterion values at these points; a wrong state gives a wrong bracket. The hit-and-run chain
  keeps its origin call.
- `region_limit_line_search` option `batch_first_search` (default `False`). With `True`, the search evaluates the complete
  probe ladder of its first search in one criterion call and takes the first state change of each ray. The ladder uses
  the recurrence of the sequential search, so the probe steps and the brackets are the same, and bisection is unchanged.
  Reason: a default search then makes at most 22 instead of 42 criterion calls, which helps a cheap criterion with few
  rows; 200 searches of 2 rays with a disk criterion made 4,400 instead of 8,239 calls (335 ms instead of 431 ms).
  Tradeoff: the ladder also evaluates the probes after an early state change, so it evaluates more rows (16,800 instead
  of 16,409 in that case), and it needs a row-independent criterion. If a point of the full ladder is not finite, the
  search falls back to the sequential first search, which evaluates only the probes that it needs.

- Add `deficit_labels`, the label-only counterpart of `deficit_to_label_score`. A row is satisfied when every deficit
  is at or below zero; NaN raises `ValueError`. It takes no weights or scorers and computes no score.
- `DeficitScoringPolicy.score` no longer checks its scorers and weights again on each call, because the frozen policy
  checked them at construction. `deficit_to_label_score` still checks them on every call. Both compute the
  violations only for the violating rows. Labels, scores, and errors are unchanged. Measured: one-row
  `DeficitScoringPolicy.score` 88 us -> 70 us; 2,000 rows x 6 requirements 601 us -> 510 us.
- Add `adaptive_batch_size: bool = False` to `random_sample`. Before, every batch held `n_sample` candidates, also when
  few rows were missing, and the region criterion evaluated every candidate. With the option, the first batch keeps that
  size, and each later batch holds the candidates expected to fill the remaining need at the acceptance fraction observed
  so far, at most `n_sample`. It is the rule of the `adaptive_batch_size` option of the SSO rejection samplers.
  The returned rows stay the same for a criterion that labels each row on its own, because both paths return the first
  `n_sample` accepted rows of one sequence of draws. In an example with 500 rows at 95 percent acceptance, the criterion
  evaluated 528 instead of 1,000 rows. Tradeoff: a passed Generator ends in another state, so its later draws change,
  and more batches can be needed (2 to 5 batches at 60 percent acceptance), so `max_iterations` can stop a request that
  the default fills. `latin_hypercube_sample` keeps full batches, because each batch is its own Latin hypercube.
  The default keeps the present batches.
- `designoptpy.core.sampling` imports `scipy.spatial.distance.pdist` at the first maximin score of a Latin hypercube design.
  Before, the module-level import loaded `scipy.spatial` with every import of `designoptpy.sso`, which reaches this module.
  Tradeoff: an import error of SciPy now appears at the first maximin score. Results do not change.
