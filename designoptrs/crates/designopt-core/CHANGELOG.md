# Change log

## Agreement with DesignOptPy

- `RungeKuttaMethod` serializes with the names of DesignOptPy. `DistanceMetric` and `StatisticalDistance` serialize with the SciPy names `sqeuclidean`, `cityblock`, and `seuclidean`.

## dev-del alignment

- Reject singular and ill-conditioned statistical distance geometry. Remove the fallback and pseudoinverse policy.
  Keep prepared parameters authoritative and retain optimized pairwise arithmetic and nearest-point refinement.

## Performance continuation

- Calculate independent Manhattan, Chebyshev, angular, and Mahalanobis pairs together. Refine competitive nearest-distance estimates to preserve scalar winners and tie order.

## Unreleased

### Staged renames retry a short Windows refusal

- Add `rename_staged(staged, destination)` and `retry_staged_rename(attempt)`. They rename staged output onto its
  destination, with `std::fs::rename` or with any one rename attempt such as `tempfile::NamedTempFile::persist`. On
  Windows, an attempt that fails with the access-denied error (Windows error 5) or the sharing violation (Windows error
  32) is tried again after waits of 10, 20, 40, 80, 160, 320, 640, and 640 ms (1.91 s in all); then the error of the last
  attempt is returned unchanged. On other systems, and for other errors, they make one attempt. Windows refuses the
  rename while another process, such as a virus scanner or the search indexer, briefly holds a staged file open. The
  functions use only the standard library, so the core crate gains no dependency. `designopt-io`, `designopt-plotting`,
  `designopt-examples`, and `designopt-xray` publish their staged output through them; on other systems than Windows,
  the X-Ray bundle export keeps its earlier retry of `PermissionDenied`. DesignOptPy `designoptpy.core.io.rename_staged`
  has the same rule. Result signal: none.

### One matching rule for choice names

- Add the module `choice_names` with the choice-name rule of `designopt_core::choice_names`: a user-supplied name
  matches a valid name when both are equal after the ASCII letters `A` to `Z` are lowered and `_` is read as `-`;
  nothing else changes. `choice_name_matches` compares a name with a valid name without allocation,
  `canonical_choice` returns the canonical spelling from a list, `choice_key` returns the normalized text,
  `choice_list` formats the valid names for an error message, and the `const fn` `check_choice_names` rejects a set
  with two names of one key and names both. The macro `assert_choice_names!(Type)` checks the `ALL` list of an
  enumeration when the crate compiles, and `choice!(text, [names])` matches a text against an inline list that is
  checked when the crate compiles. DesignOptPy applies the same rule (`designoptpy.core.choices`).
- `IndexBaseDirection::from_name`, `GoodScorePolicy::from_name`, and `BadScorePolicy::from_name` match under this
  rule. Before, they compared exactly. Result signal: none. Every name that was accepted before selects the same
  choice and gives the same result; the rule only accepts more spellings.
- `choice!(text, NAMES)` also takes the path of a `const` list, so a parse and its error message use one list;
  `unknown_choice(option, given, valid)` returns the error text `<option> must be one of '<a>', '<b>'; got '<given>'`.
  `deserialize_choice` and the macro `choice_deserialize!(Type)` read a choice of an enumeration from a serde input under
  the rule and fail with the canonical names listed; serialization stays canonical. `GoodScorePolicy` and
  `BadScorePolicy` gain `ALL` and read serde input under the rule, so a configuration file may write `Worst_Case`. Result
  signal: none.

### Step-mode and need-sized batch rule agree with DesignOptPy (breaking; result signal)

- **Breaking:** `StencilDifferentiationOptions::relative_step` and `DifferentiationOptions::relative_step` are now
  `use_relative_step_size`, the DesignOptPy name. The meaning and the default (`true`) do not change. Serialized stencil
  options carry the new key. No alias.
- **Result signal (opt-in option only):** `need_sized_batch` uses the DesignOptPy rule. It returns `full_batch` before
  the first accepted row, and otherwise `ceil(missing * proposals / accepted)` clipped to `[1, full_batch]`, in exact
  integer arithmetic. Before, it returned `ceil(1.25 * missing * proposals / accepted)` in floating point, at least
  `missing`. With `BoxRegionSamplingOptions::adaptive_batch_size = true`, the batch sizes, `proposals`, `batches`, the
  history, and the generator state after the call change. The rule has no safety factor, so a batch falls short of the
  need in about half of the cases, a request can need one more batch, and `max_iterations` can stop a request that the
  old rule completed. For a criterion that labels each row by itself, the samples do not change. The default
  (`adaptive_batch_size = false`) does not change.

### SHA-256 digests

- Add `Sha256` (`new`, `update`, `finish`; `Debug`, `Clone`, and `Default`, the hash of an empty message) and
  `sha256_hex(bytes)`, the digest of one message as 64 lowercase hexadecimal digits. The FIPS 180-4 implementation moves
  unchanged from the private X-Ray digest, so every X-Ray digest and stamp text stays bit-identical; `designopt-plotting`
  uses it for long batch export folder names. No crate gains a dependency. Result signal: none.

### Evaluation controls and call metadata of general stencil derivatives

- Add `StencilDifferentiationOptions::max_evaluations` (default `None`, no cap), a hard cap on the rows of one evaluation.
  The plan compares its rows with the cap before any model call and returns `InvalidInput`
  ("finite-difference stencil needs {rows} evaluation rows, more than max_evaluations={max}"). No row is evaluated then.
- Add `StencilDifferentiationOptions::evaluation_batch_size` (default `None`, one call with all rows). `Some(k)` cuts the
  rows in plan order into consecutive calls of at most `k` rows, and the adapter runs once per call. The derivative of a
  row-independent model does not change; a model whose batch arithmetic differs at rounding level gives other last bits.
  Groups or widths that change between calls return `Evaluation`. `Some(0)` returns `InvalidInput`.
- Add `StencilDifferentiationOptions::base_value` (default `None`): known finite rows at the single design sample, one per
  output group. The known row replaces the base row when a fitted stencil weights offset zero (forward `[0, 1]`, a
  one-sided stencil at a bound, the default Hessian), so the evaluation needs one row fewer and gives the same derivative.
  `StencilDifferentiationPlan::replaces_base_row` reports the replacement, `evaluation_points()` then omits planned row 0,
  and `sample_layouts()` keeps planned-row indices. `from_group_values` assembles one group with its own known row.
  `from_function_values` accepts at most one known row and checks its width.
- Add `StencilDerivativeResult::evaluations`: the rows sent to the model, a replaced base row excluded, also without the trace.
- Add `StencilDerivativeResult::batch_metadata`: one metadata map per model or adapter call, in call order, when the
  trace is retained. `StencilFunction` and `StencilEvaluationAdapter` gain the provided method `evaluate_with_metadata`,
  whose default wraps `evaluate` with an empty map, so existing models, adapters, and closures keep working.
- Move `FunctionEvaluation` (with `single`) from `designopt-point` coefficient recovery to the core root; the stencil
  callbacks return it from `evaluate_with_metadata`. `designopt_point::coefficients::FunctionEvaluation` re-exports it.
- Result signal: none with the default options. Every existing evaluation keeps its rows, calls, and derivatives.

### Affine rank, masked-subset positions, and distance functions

- Add `compute_affine_rank(points) -> Result<Option<usize>>`, the number of independent directions of the offsets
  `x_i - x_0` from the first row: 0 for no row, the `min < max` test in one coordinate, and otherwise the count of
  singular values above `(max(rows, d) * eps) * s_max`. `None` means unavailable (a length, an offset, or a singular
  value exceeds the float64 range), never zero. Zero columns and nonfinite entries return `InvalidInput`.
  The rule equals DesignOptPy `compute_affine_rank`. `designopt_regions::compute_convex_hull` now uses it.
- Add the `DistanceFunction` trait (a caller-defined distance, also called a custom metric) with a blanket
  implementation for closures over two row blocks, and the selector variants `closest_points_with_different_labels_with`,
  `boundary_samples_with` (named metrics, then functions), `select_max_distance_with`, and `sort_min_distance_with`.
  They keep the validation, normalization, selection rules, and ties of the plain functions. A returned block of
  another shape is `InvalidInput`, and a NaN, infinite, or negative distance is `Numerical`. Pair counts are the sums of
  the requested block sizes. A function adds no entry to `effective_metrics`, and `effective_metric` stays `None`.
  This covers metrics without a named variant, such as Hamming or Spearman distance. The plain functions do not change.
- Add `convert_index_base(is_in_subset, IndexQuery, IndexBaseDirection) -> IndexBaseConversion { positions, mask }`,
  which translates zero-based positions between a full list and the subset that a Boolean mask selects.
  `IndexBaseDirection` has the exact names `"subset-to-full"` and `"full-to-subset"` (`as_str`, `from_name`) and no
  default. `IndexQuery::Positions` converts every entry and keeps shape, order, and repetitions; `IndexQuery::Mask`
  selects source positions per column and pads shorter columns. `None` marks a full position outside the subset or
  padding. An empty mask, an out-of-range position, and a Boolean query of another row count return `InvalidInput`.
- The tests read DesignOptPy reference vectors from `tests/data/reference-vectors`; `tests/data/SOURCE-LICENSE.txt`
  describes them.

### Surrogate column selection and explicit free interpolation nodes agree with DesignOptPy (breaking)

- Add `SurrogateMapping::with_performance_measure_index` and `with_feasibility_measure_index` (default `None`, every column, no change). A zero-based index keeps the prediction columns in the given order, and a repeated index repeats its column. The response validates the whole prediction first and then selects; a design outside the trusted range gets `+inf` in every selected column. An index at or above the prediction width is an input error at the response, also for the zero-row prediction of an all-skipped group. An empty index vector is an input error.
- **Breaking:** add `SurrogateMapping::validate`, which `response` (and so `BottomUpMapping::map`) calls first. A trusted range or a measure index without the model of its group is an input error: `"performance_trusted_range requires a performance model"`, `"feasibility_trusted_range requires a feasibility model"`, `"performance_measure_index requires a performance model"`, and `"feasibility_measure_index requires a feasibility model"`, in this order. Before, a range without its model was accepted and changed nothing, because a default row has no prediction to restrict. Every mapping that supplies the model of each configured range behaves as before.
- Add `ContinuousMappingOptions::free_interpolation_nodes` (serde default `None`, the node-count grid, no change): explicit free node coordinates, one strictly increasing finite vector per functional variable inside its location bounds. Fixed points replace coincident nodes, and bounds, initial values, and component indices expand over the remaining free nodes, as for the grid. A node count other than one with explicit nodes, a wrong vector count, and an invalid vector are input errors with the DesignOptPy messages. **Breaking:** a `ContinuousMappingOptions` literal without `..Default::default()` needs the new field.

### Pooled statistics in hit-and-run thinning (breaking)

- Interface change: `HitAndRunOptions::thinning_distance_metric` is a `DistanceMetricSource` (was `DistanceMetric`).
  The default stays supplied Euclidean distance. Wrap an existing metric as `DistanceMetricSource::Supplied(metric)`.
  Supplied parameters are still checked before any predicate call. A serialized `HitAndRunOptions` writes the field
  in the tagged form of `DistanceMetricSource`, for example `{"supplied": "euclidean"}`.
- `DistanceMetricSource::Pooled(StandardizedEuclidean)` or `Pooled(Mahalanobis)` estimates the unbiased variance or
  covariance at each max-distance selection, from the earlier returned rows and the states of that thinning group
  (in this order), after the optional `thinning_normalize_dimensions` mapping. A singular estimate, such as the zero
  variance of a fixed box coordinate, returns an input error at that selection and stops the chain.
  This equals the DesignOptPy metrics `"seuclidean"` and `"mahalanobis"` without `V` or `VI`.
  Result signal: none. Seeded results with supplied metrics are unchanged.

### Evaluator metadata of design evaluations

- Add `EvaluationMetadata`: a shared, type-erased, thread-safe value (`Arc<dyn Any + Send + Sync>`) that an evaluator
  attaches to one batch evaluation. `new` wraps a value, `downcast_ref` reads it back by type (`None` for another type),
  `type_name` names its type, and `ptr_eq` tests identity. `Clone` shares the value, and `Debug` prints the type name.
  `from_arc` wraps a value that the caller already shares, so an evaluator can return its stored diagnostics without a copy.
- `DesignEvaluation` gains optional metadata: `with_metadata` attaches it, and `metadata` returns it. `new` attaches none,
  and `into_parts` drops it. Serialization skips it, so serialized evaluations do not change.
- `DesignEvaluation` equality is now written by hand: equal deficits, and both evaluations without metadata or both
  sharing one metadata value. Evaluations without metadata compare as before.
- Add `serde_json` as a development dependency for the serialization test. It is a workspace dependency already.
- Add the default method `DesignEvaluator::snapshot(&self) -> Result<Option<EvaluationMetadata>>`, which returns
  `Ok(None)`. An evaluator overrides it to give a caller-defined copy of its values for a run record. Box and component
  solution space optimization call it once before the first batch and store the value in `evaluator_snapshot`.
  Closures and every existing implementation keep the default, so no evaluation, count, or seeded result changes.

### Progress records

- Add `format_general(value, precision)`, the text of the C conversion `%.<precision>g` (Python `'%.*g' % (precision, value)`).
  Progress records of the native crates format their floating-point values with it, so they write the same text as DesignOptPy.
  The function accepts every `f64` and every precision: precision 0 counts as 1, and a precision above 800 gives
  the text of precision 800, which is the same text. No existing result, count, or seeded draw changes.
- Add `serde_json` as a dev-dependency for the reference-vector test `tests/general_number_format.rs`.

### Matthews correlation for extreme class imbalance (P15)

- `ClassificationCounts::metrics` computes the Matthews correlation coefficient (MCC) in a factored form:
  `(sqrt(tp)/sqrt(tp+fp))*(sqrt(tp)/sqrt(tp+fn))*(sqrt(tn)/sqrt(tn+fp))*(sqrt(tn)/sqrt(tn+fn))` minus the same
  product of the error counts. Each factor lies in `[0, 1]`, so no product overflows and a tiny count beside a huge
  count is kept. The old form divided each count by the total first, so `tp = 1e-308` beside `tn = f64::MAX / 4`
  underflowed and gave NaN. The change also applies to `classification_metrics`, `classification_evaluation_metrics`,
  and `classification_membership_metrics`. The other eight metrics and the errors do not change.
  Result signal: MCC values can change in the last digits (for example `fp, fn, tp, tn = 2, 1, 3, 4` now gives
  `0.40824829046386296`), and the MCC of the extreme case above is now 1 instead of NaN.
  A zero marginal sum still gives NaN.
- Add the reference-vector test `matthews_correlation_keeps_a_tiny_count_beside_a_huge_count` and the fixture note
  `tests/data/SOURCE-LICENSE.txt`, which lists every file of `tests/data/reference-vectors/`.

### Portable toolchain instructions (documentation)

- The qualification section of the README no longer points to historical result logs in disposable `.artifacts`
  folders. Code and results do not change.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- Test each coordinate-descent swap of a Latin design by its exact change in centered discrepancy. The change involves only the two swapped rows, so one proposal costs O(n d) instead of O(n^2 d). The full formula still gives the start and reported final values. Result signal: accepted and proposed swap counts and seeded designs can change when a near tie flips an acceptance decision.
- Let `differentiate` send the complete stencils of consecutive samples in one model call, up to `evaluation_batch_size` rows. Row order, values, derivatives, and budgets do not change. Result signal: `DerivativeDiagnostics::batches` and the model call sequence change (for example, 10,000 Jacobian samples of 5 coordinates make 108 calls instead of 10,000). The precedence of errors changes inside one joined batch: all model rows of the batch are checked before any derivative of the batch is assembled, so a nonfinite model row of a later sample is now reported before a derivative overflow of an earlier sample of the same batch.
- Solve the finite-difference weights of `finite_differences_derivative` once per stencil position instead of once per signal value. Results are bit-identical.
- Add `HitAndRunOptions::line_search_batched_first_search` and `RegionLineSearchOptions::batched_first_search`, default false. They evaluate the complete initial probe ladder in one predicate call. For a deterministic predicate that labels rows independently, brackets and samples do not change. The options make fewer calls but evaluate more rows, which helps host-language callbacks and can slow a predicate with a high cost per row.
- Probe the two rays of a hit-and-run directional move in shared predicate calls of one or two rows. Each ray keeps its probing and bisection rules. Evaluated rows and returned samples do not change for a deterministic row-independent predicate. Result signal: `calls` is about halved, and the optional evaluation history interleaves the two rays.
- Keep the fast nearest-distance estimates above one million query-reference pairs by processing the query rows in blocks of at most one million pairs. Only a reference set of more than one million rows still streams every scalar pair. Values and work counts do not change.
- Scan only the unvisited rows in `sort_min_distance` and stop a start once one segment reaches the best longest segment, which can no longer win. Paths, distances, and counts are bit-identical.
- Check the query set of farthest-first selection once for ordinary norms and refresh one reused column of estimates per selected point. Selections, distances, and counts are bit-identical.
- Cache standardized-distance square roots in `PreparedDistanceMetric`; the field is not serialized. Reduce scalar Euclidean, squared, standardized, Manhattan, and Chebyshev distances while iterating, so `distance` makes no allocation for them. Results and errors are bit-identical.
- Build the stable self-distance matrix of `sort_min_distance` from one triangle and mirror it, except for cosine and correlation. Values and errors are bit-identical.
- Compute the merged support order and interval widths of a `FunctionalVariable` once at construction. Per design row, place the values in that order and skip the repeated location checks. Curves and errors are bit-identical.
- Locate each new planar Lloyd site by walking across triangles from the last created triangle instead of scanning all triangles. The tessellation and relaxed samples do not change. Result signal: `LloydWork::triangulation_tests` and `total` fall (for 400 sites, 581,105 to 105,611 orientation tests), so a run can reach or avoid `maximum-geometry-work` at a different point.
- Reuse the matrices and vectors of the higher-dimension Lloyd circumcenter test across simplex bases. Arithmetic, vertices, and work counters are unchanged.
- Rank Maximin Latin candidates with bounded sum-of-squares estimates and exact refinement of competitive pairs. Quality values are bit-identical.
- Evaluate hit-and-run probe points through one reused physical row buffer instead of allocating index, label, and matrix arrays per probe. Results are bit-identical.
- Reuse the stencil weight-cache key buffer and write simple-path stencil rows directly into the plan matrix. Results are bit-identical.
- Compute the query-independent constants of an interpolation interval once per interval in `InterpolationCurve::evaluate` and reserve its output. Values and errors are bit-identical.
- Count each row's coordinates outside the strict box once in `bounding_boxes`, so every relaxed-face test costs constant time. Boxes are bit-identical.
- Select distance-thinned hit-and-run states with the batched nearest-distance routine and kept physical references. Selected rows are bit-identical.

- Rename the derivative startup setting to `startup_polynomial_degree`.
  Keep its default, interpolation, and continuation behavior unchanged.
- Rename callable and surrogate auxiliary records and fields as metadata.
  `CallableMappingResponseMetadata` retains direct system and combined metadata variants.
  Rename grid `evaluation_data` to `function_metadata`; preserve the original metadata value.

- Add exact workflow names on good/bad score policies through `as_str` and `from_name`.
  Share these names across adapters while retaining numerical defaults and archive serialization.

- Add localized Rust Basics Teaching (`RBT`) comments and an ordered source-reading roadmap.
  Keep language explanations separate from mathematical documentation and preserve all algorithm tokens.
- Add row-wise `box_volumes` with checked scalar or per-row factors, including empty-batch validation.
  Preserve the scalar compensated kernel, final infinity/subnormal signals, and positive dimension requirement.
- Prepare owned deficit-conversion settings once for mapped and prediction evaluators.
  Reject invalid settings before model work. Keep standalone mutable policies free of hidden caches.
  Infer widths from effective side weights while validating every supplied value.
  Reject reversed finite scalar limits even when the output group has zero columns.
- Add `BoxRegionSamplingOptions::adaptive_batch_size`, default false. With it, each uniform batch of `sample_box_region` after an accepted row proposes `need_sized_batch(missing, proposals, accepted, count)` rows: `ceil(1.25 * missing * proposals / accepted)`, at least the missing count and at most `count`, still capped by the remaining `max_proposals` budget. For a criterion that labels each row by itself, the samples are those of the default. Result signal (option only): `proposals`, `batches`, the history and the generator state after the call differ, and more, shorter batches can reach `max_iterations` sooner. A Latin method with the option returns an input error. Measured at acceptance 0.9 and 1000 rows: 1157 criterion rows instead of 2000.
- Add `need_sized_batch`, the shared batch rule of `BoxRegionSamplingOptions::adaptive_batch_size` and `RegionSamplingOptions::adaptive_batch_size`.
- Add `PreparedDistanceMetric::distances_from(query, points)`, which compares one query with each row of a matrix. Each value has the bits of `distance`, and the first failing row decides the error. The query is checked once and one workspace is reused.
- Result signal: `integrate_ode_runge_kutta_with_outputs` reuses the model output that the first stage of each interval returns at the stored interval start (first node zero, matching time bits). Only the last time row, and rows without such a stage, need an additional call. `output_evaluations` changes from n to 1 for the built-in methods (0 when `auto` finds no output). Model calls drop from `s*(n-1)+n` to `s*(n-1)+1`. States, derivatives, outputs, and errors are unchanged for deterministic models. A stateful model sees fewer calls.
- Add `designopt_core::parallel` (INT-03): `WorkerCount` (default `WorkerCount::ONE`, the serial loop on the calling thread), `map_ordered` and `try_map_ordered`, which return the outputs in input order and the serial first error for any worker count, and `item_stream(seed, item)`, one ChaCha8 stream per work item. The loops use `std::thread::scope` and keep no thread pool. Opt-in parallel options of the other crates use this module. No existing behavior changes.
- Add `evaluate_samples_per_row(function, samples, output_shape, workers)`, the per-row form of `evaluate_samples` for a thread-safe `Fn + Sync` model. The default is `WorkerCount::ONE`, the serial loop. Values, checks, and the error of the lowest failing row are those of `evaluate_samples` in `PerRow` mode. A model with shared state can observe its calls in another order, and calls for rows after a failing row (result signal: the number and order of model calls). `evaluate_samples` is unchanged.
- Add `pairwise_distances_with_workers(first, second, metric, workers)`. It fills contiguous blocks of output rows on up to `workers` threads (default for `pairwise_distances`: `WorkerCount::ONE`). Every distance keeps its bits, and the error is the first failing pair in row-major order, for any worker count. Outputs with fewer than about 2^18 coordinate operations per block stay serial. Every positive worker count is valid; the fill uses at most one thread per output row. `pairwise_distances` and all decision algorithms are unchanged.
- Added `label_deficits`, the sign labels of `score_deficits` without scores, weights, or policies.
- `select_max_distance` now checks the query set once also for the city-block, Chebyshev, cosine, correlation and Mahalanobis metrics, as it already did for the Euclidean family. Each selection step fills one reused column with the arithmetic of the matching matrix kernel, instead of building a new decision matrix with two range scans. Cosine and correlation rows are scaled once. Selected indices, selection distances, `distance_evaluations` and errors are bit-identical. With 4000 queries in five coordinates, city-block selection takes about 0.18 s instead of 0.43 s, cosine about 0.19 s instead of 1.7 s, and Mahalanobis about 0.75 s instead of 2.1 s.
- stencil plan construction reuses its fitting buffers (fitted offsets, nodes, cache key, used indices) and looks up cached weights once per hit. Results are bit-identical. A Jacobian plan for 2000 samples x 10 coordinates took about 15 ms instead of 26 ms.
- Add `DesignEvaluation::into_parts(self)`, which gives back the performance and physical feasibility deficit matrices without a copy.

### Geometry interface decisions

- Avoid heap allocation for box measures with omitted or exactly-one weights.
  Retain reference division, fraction-product order, compensated exponents, and final range and rounding signals.
- Document raw weighted/reference measure range signals separately from DesignBox.measure finite-result validation.
- Retain positive-label radial growth as an explicit native extension after removal of the target Python helper.

### Differentiation and mappings

- Default custom stencils to relative steps and add typical coordinate scales plus independent bounds.
  Replace scalar layout getters with per-sample blocks and fitted coordinate records, without aliases.
- Fit shifted/shrunk bounded stencils, skip fixed-coordinate probes, retain all participating nonzero weights,
  and validate node distortion and polynomial moments before callback work.
- Divide derivative scales sequentially and permit representable results with subnormal steps.
  Preserve signal endpoint decisions and stored-weight literal sums.
- Add independent surrogate trusted ranges, positive-infinite skipped predictions, and optional skip masks.
  Permit equal location endpoints for one-node functional setup.

### Decisions, sampling, and measures

- Correct worst-case weighting to multiply positive deficits and divide nonpositive margins.
  Add four membership metrics and use population proportions for Matthews correlation.
- Add proposal caps to complete-batch box-region sampling and preflight hit-and-run transition budgets.
- Accumulate weighted/reference box measures with separated binary exponents.
  Return final overflow as positive infinity and underflow as zero after validating every option.

- Interleave four independent Euclidean norm reductions within pairwise batches. Preserve each pair's arithmetic order, underflow checks, and first-error behavior.

- Reuse distance workspace in pairwise and nearest-point scans. Cache fixed variance roots and cosine/correlation row preparation within each batch. Keep stable scalar arithmetic, numerical errors, deterministic ties, and actual comparison counts unchanged.
- Fix false radial growth from exact centroid points in asymmetric positive populations. Use exact binary sums and `n * point - positive_sum` numerators before normalization, with no epsilon cutoff. Round the returned centroid to nearest `f64` with ties to even, preserve tiny real directions, and report unrepresentable nonzero direction components as numerical errors.
- Use incremental Delaunay triangulation for two-dimensional Lloyd geometry, with filtered exact-sign predicates, mesh certification, all-site circumcenter verification, and complete cocircular incidence.
- Add `LloydWork.triangulation_tests` to the bounded total work count. Keep exhaustive enumeration and its binomial preflight above two dimensions, with existing Lloyd defaults unchanged.
- Export the separate Lloyd implementation's configuration and evidence types, and document its explicit geometry, boundary, stopping, and work-limit policies.
- Add typed optional mapping results, callable feasibility precedence and defaults, and retained separate callback outputs without opaque Python storage.
- Add mutable surrogate mapping predictors with finite mean validation, absent-group defaults, original typed prediction evidence, and explicit metadata-retaining numeric bridges.
- Add source-backed opposite-label boundary selections, farthest-first selection, and multi-start nearest-neighbor path ordering with fixed supplied or pooled metrics and actual work counts.
- Add vectorized bounded-ray state-change searches with mutable predicates, optional evaluation traces, and explicit tolerance, iteration, and precision stop signals.
- Add unit-box radial positive-label growth with L1-normalized moves, unique sorted sample rows, and separately prepared nearest-positive relabeling geometry.
- Add caller-selected finite-difference stencil plans with grouped mutable model and evaluation-adapter callbacks.
- Add stored Jacobian and Hessian assembly with shared-base response reuse, Python step defaults, and optional evaluation traces.
- Preserve Hessian polynomial moments when pruning negligible stencil coefficients and validate physical offsets before callbacks.
- Add fixed-mask mapping construction and full-design bounds, initial-value, and component-index reduction.
- Add sample-axis classification membership reduction with retained test dimensions and undefined-population NaN ratios.
- Add functional design-space setup with per-variable node grids, fixed-support replacement, and expanded bounds, initial values, and component groups.
- Add source-aligned signal differentiation on validated uniform coordinate vectors, with shifted stencils and normal step-product checks.
- Add singular-value coefficient-conditioning diagnostics and expose ill-conditioning signals on custom-stencil results without global warning side effects.
- Add mutable custom interpolation factories with sorted support data and caller-defined real-array curves, without thread-safety or static-lifetime requirements.
- Add vectorized and per-row callback evaluation with finite sample-major outputs, retained trailing dimensions, and declared empty-batch shapes.
- Require authoritative positive-definite Mahalanobis covariance geometry and reject singular or ill-conditioned inputs.
- Add region-filtered uniform and Latin sampling with complete target-sized proposal batches, bounded iterations, explicit partial results, and separate region and candidate-quality evidence.
- Add finite weighted solver residual conversion with signed infinity placeholders, preserved raw deficits, and explicit overflow or nonzero-product underflow errors.

## 0.1.0 - 2026-10-22

- Add validated design boxes, uniform sampling, and mutable evaluator contracts.
- Add stable default deficit scores with inactive and rejecting infinity signals.
- Add signed measure conversion with explicit or automatic normalization and separate side weights.
- Add serialization for validated boxes and evaluations.
- Diagnose unrepresentable finite requirement deficits and scores.
- Add Latin hypercube and full factorial designs and budgeted rejection sampling with optional evidence.
- Add native response mappings, fixed-variable adapters, and mapped evaluators with optional diagnostics.
- Add separate geometric, Euclidean, and weighted worst-case score policies without changing labels.
- Add seven fixed-grid explicit Runge-Kutta methods, validated custom tableaux, held external inputs, and optional stage history.
- Return completed integration prefixes when derivative evaluation budgets end.
- Preserve positive-infinity model rejection under lower-only and fully inactive mapping limits.
- Validate supplied scalar factors and weights before expanding zero-column groups.
- Follow Python worst-case ranking weights and reject restrictive infinite limits as invalid configuration.
- Add polynomial finite-difference weights, shifted signal differentiation, bounded Jacobians, and mixed Hessians.
- Retain optional derivative evidence and complete-sample budget termination.
- Add low-pass, filtered-derivative, and Spencer signal filters with optional validated chunk continuation.
- Add box coordinates and signed classification, rotated ellipsoids, primitive shape constructors, and ellipsoid measures.
- Add stable relative box changes and prepared norm, statistical, cosine, and correlation distances.
- Add functional-variable mapping with fixed-node replacement and native shape-preserving cubic or linear interpolation.
- Add optional ODE auxiliary outputs evaluated at stored points, with separate output-evaluation counts.
- Preserve small finite endpoint differences in relative box changes and diagnose displacement underflow instead of reporting zero.
- Add independent mutable good-design and bad-design scoring callbacks with validated finite row-aligned outputs.
- Reject unaddressable sample matrix sizes and nonfinite custom-tableau weight reductions before numerical work.
- Add structured xy-indexed design grids with scalar output groups and optional typed metadata.
- Add binary confusion masks and classification metrics with explicit undefined-population NaN signals.
- Add strength-two Latin designs, candidate quality ranking, and bounded centered-discrepancy coordinate descent.
- Normalize tiny finite-difference nodes upward to preserve representable derivative coefficients.
- Add hybrid hit-and-run sampling with adaptive shell proposals, bounded initialization, distance thinning, and optional chain evidence.
- Distinguish predicate-budget exhaustion from unsuccessful initialization and retain completed sample prefixes.
- Add Jacobian reconstruction from stored response blocks with literal supplied weights and compensated product accumulation.
- Add strict and projected-face relaxed bounding boxes from finite labeled point clouds.
- Add unbiased pooled statistical distance preparation with explicit singular rejection, Euclidean fallback, or Mahalanobis pseudoinverse.
- Diagnose weighted-product and squared-distance underflow instead of returning false exact zero distances.

- Accelerate ordinary public Euclidean, squared, and standardized pairwise matrices with guarded squared-difference sums.
  Check safe input bounds once for contiguous batches. Preserve stable scalar/selection arithmetic, extreme errors, exact zeros, and counts.
  Ordinary floating-point matrix values can differ by validated rounding amounts.
