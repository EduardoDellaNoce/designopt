# Changelog

## Unreleased

### The bundle export uses the shared staged-rename retry on Windows

- On Windows, `export_bundle` and `BundleEvidence::write` publish the staged bundle folder through
  `designopt_core::rename_staged`: a rename that fails with the access-denied error (Windows error 5) or the sharing
  violation (Windows error 32) is tried again after waits of 10, 20, 40, 80, 160, 320, 640, and 640 ms (1.91 s in all).
  Before, the export retried only the access-denied error (`PermissionDenied`), at most 20 times, 50 ms apart (about 1 s
  in all). Now a sharing violation is also retried, and a longer hold is covered. Other systems keep the earlier rule:
  `PermissionDenied`, at most 20 attempts, 50 ms apart. Result signal: none.

### One matching rule for choice names

- The workbook options `marker_colors_criterion` and `initial_view` match under the choice-name rule of
  `designopt_core::choice_names`: a user-supplied name matches a valid name when both are equal after the ASCII
  letters `A` to `Z` are lowered and `_` is read as `-`; nothing else changes after the surrounding white space is
  removed. Before, they folded ASCII letter case only. Matplotlib marker and line-style codes stay exact, because
  Matplotlib distinguishes `x` from `X`. Result signal: none. Every name that was accepted before selects the same
  choice and gives the same result; the rule only accepts more spellings.
- User-written configuration JSON (`XRayConfig`, for example through the binding `XRayDomain.from_json`) reads every
  choice value under the same rule: `projection_view`, `marker_criterion`, `requirement_space`, and the enumerated
  values of `optimization_options` (`requirement_space`, `growth_adaptation`, `trimming_order`, `leanness_order`,
  `apply_leanness`, `trimming.passes`, and the score policies). So `"MATRIX"` selects `matrix`. Field names stay exact,
  and serialization stays canonical. `MarkerCriterion` and `ProjectionView` gain `ALL` and `as_str`. Matplotlib codes
  (markers, line styles, the paint `none`) and sampler IDs keep their exact names. Before, these values were compared
  exactly. Result signal: none; a configuration that loaded before loads to the same values.

### Random violation markers draw from their own stream (result signal)

- Result signal: `MarkerCriterion::Random` now draws its markers from stream 1 of the ChaCha8 generator of the seed,
  and the samples stay on stream 0. This holds for model projections (the serial loop and
  `compute_projections_in_parallel`), stored projections (`compute_stored_projections`), and relabels
  (`relabel_projections`, from stream 1 of the relabel seed). Before, the markers came from stream 0: in a model run
  they advanced the sample stream after each pair, so under the Random criterion the samples of the second and later
  pairs differed from those of the Worst criterion. Now, for one seed, the samples do not depend on the marker
  criterion; seeded Random markers differ from earlier runs; the Worst criterion and `None` change nothing.
- More than one projection worker with the Random marker criterion is no longer an input error: the result and the
  progress counts equal those of one worker. This supersedes the clause "More than one worker with the Random marker
  criterion is an input error." of the entry on `compute_projections_in_parallel` below.
- Session files of earlier runs still load, because the session check reads only whether a random marker names a
  violated column; it does not replay the draw. Reason: the separate marker stream of DesignOptPy `marker_generator`.

### Results workbook export

- Add `XRaySession::results_workbook() -> Result<Vec<u8>>` and `XRaySession::export_results_workbook(path)`, the XLSX
  results workbook of DesignOptPy `XRaySession.export_results_workbook`: sheet `Results` (and `Results 2`, ... after
  1,048,575 data rows, each with the header) with the panel index, the axis names, the designs, the raw measures
  when retained, the deficits, the classification, and four Booleans; and sheet `Columns` with the `column`, `kind`,
  `source`, `index`, and `unit` of each column. Nonfinite numbers are the texts `inf`, `-inf`, and `nan`; names and
  units are text cells after the apostrophe rule, so a name such as `#N/A` stays text. A table wider than 16,384
  columns, a control character in a name or unit, and a name cell of more than 32,767 characters fail before any
  file is written, with the DesignOptPy messages. The export needs current projections (`StaleResult` otherwise)
  and a new destination (`Io` otherwise). Memory: the cell table and the archive both stay in memory. The window and
  the bundle do not change. Result signal: none.
- Add the tests `results_workbook_matches_the_python_reference_cells` (with `G050-results-workbook.json`),
  `results_workbook_keeps_names_that_equal_error_values_as_text`, `results_workbook_rejects_names_longer_than_a_text_cell`,
  `results_workbook_refuses_an_existing_file`, and the private `rows_continue_on_new_sheets`.

### Imported-workbook identity

- Add `SourceWorkbook { path, size_bytes, modified_utc, sha256 }` and the field `XRayConfig::source_workbook: Option<SourceWorkbook>`
  (default `None`; saved records without the field read back with `None`). The workbook file readers set it: the
  canonical path without a Windows verbatim prefix, the file size, the modification time as UTC text with nine
  fraction digits (`None` before 1970 or after 9999-12-31T23:59:59.999999999Z), and the SHA-256 digest of the file,
  streamed in 1 MiB chunks within `zip.max_file_bytes`. DesignOptPy writes the same text for the same file. A value tree
  and `configuration_workbook` give `None`. Result signal: none; `numerical_configuration` leaves the record out, so it
  never makes evidence stale. The session schema stays version 5.
- Add the tests `reading_a_workbook_file_records_its_path_size_time_and_digest` and
  `workbook_identity_does_not_change_the_numerical_configuration`.

### OpenDocument workbook input

- `read_xray_workbook`, `read_xray_workbook_choosing_evaluator`, and `read_xray_workbook_with_samples` read
  OpenDocument spreadsheets (`.ods`, in any letter case) through the renamed `designopt_io::workbook` readers, after the
  bounded OpenDocument preflight. A blank `Color of points where violated` cell of an `.ods` workbook gives the
  background color of its cell style chain, as in DesignOptPy. Every other path stays an XLSX workbook, so an `.xlsx`
  read does not change. Result signal: none for XLSX files.
- The window file browser lists `.ods` files for an input, and its hints name both formats. Saving a workbook stays
  `.xlsx`, because the writer writes XLSX only.
- Add the test `opendocument_workbook_follows_the_python_reference_vector` with the file
  `G332-opendocument-readers.json`, and the dev-dependency `zip` 9 (the version and features of `designopt-io`, no new
  crate in `Cargo.lock`), which builds the test archives.

### Styled projection export

- Add `projection_style(config)` and `XRaySession::projection_svg_with_style(index, style, options)`: a projection
  drawn by `designopt_plotting::projection_svg` with the violation colors and texts of the performance quantities, the
  pair's variable labels, and the physical feasibility layout of the configuration, as the DesignOptPy X-Ray app draws
  it. `projection_svg`, `export_svg`, and the bundle export keep their output. Result signal: none.
- `projection_style(config)` returns `Result<ProjectionStyle>` and carries the display options of
  `XRayConfig::display` into the style: the marker shape, area `s`, outline width `linewidths`, opacity `alpha`, and
  fill or outline color of the valid, bad, and physically infeasible layers, and the color, width, dash pattern, and
  opacity of the interval guides and the solution box (`linestyle` `none` or a zero width hides them). Widths in
  points become pixels with the factor 100/72 of the figure, as the window converts points to its own unit. The
  default display options keep the style. With `marker_criterion` `None`, the style has one class "Bad design" in
  `designopt_plotting::style::BAD_COLOR`, and `projection_svg_with_style` draws every violated row in that class, as
  the window does. An open mark or a `+` or `x` mark with `linewidths` zero draws nothing, in the plot and in the
  legend key, as in Matplotlib; the row counts stay.
- A set display key that the figure cannot draw is an `InvalidInput` error that names it: an `edgecolors` without
  `facecolors` or with another color than `facecolors`, `axis_labels_options`, `legend_options`,
  `draggable_lines_color`, `draggable_line_options`, `patch_relative_width`, `patch_alpha`, and `patch_options`.
  Result signal: the new error; no status or flag changes.
- Visible change: in the styled projection export, a `+` or `x` mark takes its paint from `facecolors`, as Matplotlib
  draws these markers in the face color and ignores `edgecolors`. `facecolors` `none` draws no `+` or `x`, also with
  an `edgecolors` color; `facecolors` with a color draws them in that color with `linewidths` as the stroke width,
  also with `edgecolors` `none`. Before, both combinations showed the opposite visibility: the edge color drew the
  strokes, and `edgecolors` `none` set the stroke width to zero. A fillable shape with `edgecolors` `none` now keeps
  its `linewidths` and draws no outline (`MarkerOptions::outline` `Some(false)`). `facecolors` and `edgecolors`
  `none` together still draw no visible mark, now as a mark without face and outline.
- Visible change: `projection_style` passes line widths in points (`LineOptions::width` of `designopt-plotting` is
  now in points), and the figure converts them with 100/72 pixels per point, so configured widths draw as before.
  The default guides and box now draw the DesignOptPy point widths (1.2 and 1.8 points) at that factor, so they are
  wider than before.
- `projection_style` now draws `axis_labels_options` (`fontsize` and `color` of the axis labels) and `legend_options`
  (`fontsize` of the legend entries) in points, at 100/72 pixels per point and without the Display text scale of the
  window. This supersedes `axis_labels_options` and `legend_options` in the list of rejected keys above; the error
  for them goes away. The rejected keys are now the two-color marks, the current-box keys, and the selection-patch
  keys.

### Custom strategies for the trim of stored observations

- Add `StoredTrimCallbacks` (`measure`, `ordering`, `trimmer`), `trim_stored_box_with`, and `compute_stored_trim_with`.
  A custom box measure, exclusion order, or trimmer replaces the built-in strategy of the stored trim, as
  `BoxSsoOptions.measure`, `.trimming_orderer`, and `.trimmer` do in DesignOptPy. Custom trimmer results are checked
  for the pass cap, containment in the valid-row extent, and a finite nonnegative measure, in the order of
  DesignOptPy. A custom measure with the built-in trimmer and more than one trimming worker is an input error before
  any trim work. With a custom measure or trimmer, the job clock is checked between the stages only.
  `trim_stored_box` and `compute_stored_trim` delegate with empty callbacks. Result signal: none.

### Raw-measure conversion options and a common bad-design class (breaking)

- Add `MeasureDeficitOptions` (`normalization_factor`, `weight`, `weight_lower_limit`, `weight_upper_limit`; default
  automatic scales and unit weights) and `XRayConfig::performance_deficit_options` and `physical_deficit_options`, the
  DesignOptPy options of the same names. `MeasuresEvaluator`, the stored conversion, and the limit relabel apply them;
  a custom evaluator that returns deficits ignores them. `XRayConfig::validate` rejects empty vectors, vectors with
  neither one entry nor one per quantity, nonpositive or nonfinite factors, and nonpositive or nonfinite weights,
  naming the field. The options are numerical inputs. Saved records without them read back with the defaults.
  The reference vector `G047-stored-deficit-options.json` checks the stored conversion against DesignOptPy.
- **Breaking:** `XRayConfig::marker_criterion` is now `Option<MarkerCriterion>`. `None` computes exactly as
  `Some(Worst)` and keeps evidence current when it replaces `Some(Worst)` or the reverse; the native window then
  shows the new classes without a new computation. It draws every bad sample in one class "Bad design" with
  `designopt_plotting::style::BAD_COLOR` and a diamond, and the SVG export draws the violated layer in that color.
  The JSON form of `None` is `null`. `configuration_workbook` leaves the `marker_colors_criterion` row out for `None`,
  so the workbook reads back as `worst`.
- Result signal: none. The defaults keep every deficit, label, marker, and seeded result.

### Workbook style, sampling, and physical-limit options (breaking)

- Add `XRayConfig::display` (`XRayDisplayOptions`, default: every key `None`, the native style) with the records
  `MarkerStyleOptions`, `LineStyleOptions`, `TextStyleOptions`, `LegendStyleOptions`, and `PatchStyleOptions`, and
  the value types `PaintColor`, `MarkerCode`, and `LineStyleCode`. The codes are the Matplotlib codes in the JSON
  record and in `as_str`. `XRayConfig::validate` checks the numeric domains. The display options are not numerical
  inputs: `numerical_configuration` resets them, so a style edit keeps projections current.
- The X-Ray workbook reader accepts every Other Options name of DesignOptPy: `maximum_evaluation_batch_size`,
  `sampling_options`, `plot_options_valid`, `plot_options_bad`, `plot_options_physically_infeasible`,
  `plot_options_intervals`, `plot_options_box`, `axis_labels_options`, `legend_options`, `draggable_lines_color`,
  `draggable_line_options`, `patch_relative_width`, `patch_alpha`, `patch_options`, `physical_lower`, and
  `physical_upper`. A style row reads only the portable keys of its group and fails for any other key, naming it,
  because the native window is not Matplotlib. `sampling_options` becomes the JSON options of the sampler; a whole
  number above 2^53 stays a JSON float and a nonfinite number fails, where DesignOptPy keeps Python objects.
  `physical_lower` and `physical_upper` read a scalar or a one-row or one-column vector, one entry per physical quantity.
- **Breaking:** the Other Options name `batch_size` is now `maximum_evaluation_batch_size`, the DesignOptPy name; the
  field `XRayConfig::batch_size` keeps its name. `batch_size` is an unknown name and fails.
- **Breaking:** the batch size, the sampler options, and the physical quantity limits now come only from the Other
  Options rows; a blank or absent row gives the default (10000, `{}`, and `(-inf, 0]`), as for the other shared options.
  A workbook written by an earlier `configuration_workbook` with nondefault physical limits, sampler options, or batch
  size therefore reads the defaults until it is written again. The `Native Configuration` sheet still gives the sampler
  ID and version.
- `configuration_workbook` writes `maximum_evaluation_batch_size` after `optimization_options`, then `sampling_options`
  when the sampler holds options, each set display option, and `physical_lower` and `physical_upper` when physical
  quantities exist, before `physical_feasibility_columns`. A sampler option without a spreadsheet literal that reads
  back to the same JSON value fails, naming its key.
- Result signal: a workbook that sets none of the new rows reads the same configuration as before, except the three
  native-sheet values of the breaking item above.
- The native window (`gui` feature) applies the display options: marker shape, size, fill, edge, width, and opacity
  of the valid, bad, and infeasible classes; color, width, dash pattern, and opacity of the sample-box extensions and
  casing and of the current box lines; the current box color in the lines, handles, box fields, and slider ranges;
  axis label and legend font sizes; and selection patches. Sizes convert from points with the factor 4/3.
  `patch_relative_width` sets the grab tolerance of a bound line, `max(w * (upper - lower), 6 GUI points)`.
  Unset options keep the native look. The bundle and `export_svg` keep their fixed SVG style.

### Workbook violation colors read the Matplotlib color forms

- The `Color of points where violated` text of an X-Ray workbook now follows the color rules of DesignOptPy: hexadecimal
  codes of any channel width with or without `#`, `C<n>` colors of the default Matplotlib cycle, every name of the
  Matplotlib 3.11.1 color table (CSS4, base codes, `tab:`, and `xkcd:` names; long names in any letter case), `#rgba`
  and `#rrggbbaa` forms, and gray levels in [0, 1]. The numeric literal of three entries still gives the RGB triple.
  Before, the reader accepted `#RRGGBB`, seven names, seven codes, and the numeric literal. The values equal the
  DesignOptPy values; the reference vector `G045-violation-color-text.json` checks them. The table is the generated
  module `src/color_names.rs`; the Matplotlib license is in `data/matplotlib-LICENSE.txt`.
- Result signal: the text `none` fails with `the color 'none' draws nothing; choose a visible color`, as in
  DesignOptPy. It failed before as an unknown color, with another message. Texts that read before keep their color.

### Archived effective options describe the executed run (result signal)

- Result signal: the `effective_options_json` value of a diagnostic archive now holds the effective options of the
  run (`BoxOptimizationResult::effective_options` of `designopt-sso`): the allocated phase limits and their sum, the
  executed sample schedules, and the clipped initial growth rate. Before, it held the requested options, although the
  key claimed the effective ones. Reason: DesignOptPy writes the effective options under the same key.

### The optimization options cell writes the leanness order

- The `optimization_options` cell of an X-Ray workbook now writes `leanness_order`, the new box option of
  `designopt-sso`. Before, the cell had no such name, so a workbook lost a nondefault leanness order in the shared cell.
  The reader accepts the name through the box batch-table column.

### Archived stage times keep unavailable stages missing (result signal)

- Result signal: the `<prefix>_generate_seconds`, `_evaluate_seconds`, `_label_seconds`, and `_trim_seconds` values of a
  diagnostic archive are `Missing` when the stage did not run in that iteration, because the stage times of
  `IterationTimings` in `designopt-sso` are now optional. For example, a consolidation batch that meets its purity has
  no trim, so its `_trim_seconds` is `Missing`. Before, the value was `0.0`. `_total_seconds` is always a number.
  Portable session JSON writes `null` for such a stage and still reads earlier numbers.

### Archived trimming measures describe the trim (result signal)

- Result signal: the `<prefix>_trimming_measure` value of a session archive now holds the measure of the trimmed box,
  because `BoxIterationRecord::trimming` of `designopt-sso` no longer takes the lean box after iteration leanness.
  Before, it held the measure of the lean box. The `<prefix>_measure_after` value still holds the accepted lean measure.

### The optimization options cell writes the evaluator metadata switch

- The `optimization_options` cell of an X-Ray workbook now writes `save_evaluation_metadata`, because box options and
  records keep the evaluator metadata. Before, the cell left the name out. The reader accepts a true value now.
- The cell leaves out `minimum_growth_exponent`: its shared form is the nested `growth_adaptation_options` cell, which the
  writer does not write. The "Native Configuration" sheet keeps the full options record with both new fields, and a
  record without them reads back with their defaults.

### A bundle export survives a briefly held file on Windows

- `export_bundle` and `BundleEvidence::write` publish the staged bundle folder with one rename. On Windows, a file
  scanner or indexer can briefly hold a newly written file, and the rename then fails with "Access is denied".
  The rename is now tried again, at most 20 times, 50 ms apart. Other errors return at once.
  Before, about 1 in 15 saved runs of the X-Ray example binaries failed this way.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- The native window checks a projection result in the worker thread. The worker runs the record checks of `XRaySession::commit_projections` on its own result. The window then only checks that the result still matches the inputs. A failed check arrives as a job error with the same text. With 50,000 stored rows and 28 pairs, the window thread now spends about 1 ms instead of about 600 ms on a commit.
- A clone of an `XRayDomain`, such as the snapshot of a job, shares the serialized configuration texts. The window does not serialize again what the job serialized.
- `commit_projections` selects the stored rows of every pair once and compares each panel with its source rows without copies. It scans the stored values once. A commit with 50,000 stored rows takes about half the time.
- `ConfigurationStamp::configuration` and `ConfigurationStamp::numerical_configuration` are shared texts (`Arc<str>`). A stamp shares them with its domain and copies no text. The JSON form of a stamp is unchanged. Before, each stamp copied both texts, and with stored rows each text holds every observation.
- The window builds and moves the marker mesh only for projections that the scrolled view shows. A projection that scrolls into view moves its kept mesh once. Result signal: the `shapes` count of `HeadlessRenderSummary` excludes the meshes of projections outside the view; the `primitives` count is unchanged.
- Each marker of a projection is tessellated directly into the panel mesh, without a list of shapes with one entry per marker. The triangles are unchanged.
- `XRayDomain::replace_config` no longer scans every stored value when the edit keeps the shared stored observations. It compares only their names and widths. A bound edit with 200,000 stored rows takes about 0.06 ms instead of 4 ms.
- The edited-field marks, the class-table note, the Values from Plot hint, the optimization state in Post-processing, and the enablement of Save figures and data use the last throttled input comparison of the window, not a new comparison in each frame. Result signal: with a live collaborator input, these flags can follow a change of that input up to 0.5 s later. Window edits take effect at the next frame, as before. Selection, Save, and commits compare again themselves.
- An idle window repaints every 0.5 s only while a live evaluator or sampler input observer exists, or while the History list is open. Before, every idle window drew the whole window and every sample twice per second.
- Stored projections select the eligible rows of all pairs in one pass over the rows. With 50,000 rows and 28 pairs, planning takes 13 ms instead of 61 ms.
- Add `workbook::read_xray_workbook_with_data`. It reads an X-Ray workbook from values that `read_xlsx` already read and reads only the cell fills from the file. The window and the command line use it, so opening a workbook reads and parses its values once. With 50,000 stored rows the open takes about 1.0 s instead of 1.7 s.
- Job and commit staleness checks use `XRayDomain::stamp_matches` and build no new stamp.
- `compute_stored_trim` takes the `JobControl` of its job. It checks cancellation and the deadline between the stages of the stored trim and after the trimmer. Result signal: a stored trim that ends after the deadline returns `XRayError::DeadlineExceeded` and installs no box; before, it committed its box. A cancelled stored trim stops at its next stage. An uninterrupted trim is unchanged.
- Projection labels are computed with one copy of each deficit matrix instead of two. Stored projections and the stored trim label the stored deficits without a copy when every quantity is active.
- Violation markers are selected without a list per bad sample. Markers and the random stream are unchanged.
- A stored projection or trim job scans the stored values once and copies no raw measure matrix that its result does not keep. `XRayWorker::start` no longer plans a stored projection job on the calling thread; the job plans it and reports the same errors.
- `XRaySession::results_csv` writes each field directly into the output bytes and makes each name spreadsheet-safe once. The text is unchanged. An export of 366,000 projection rows takes 1.5 s instead of 4.1 s.
- Matrix and vector numbers of sessions and configurations are read directly into floating-point values and written without a temporary string per infinity. The JSON text, the accepted values, and the error messages are unchanged. Reading a 274 MB session takes 1.4 s instead of 1.8 s.
- Add `relabel_projections`, `relabel_scope`, `RelabelScope` and `RelabelRecord`. They compute the labels of retained model projections again without a sampler or model call. `RelabelScope::Labels` covers edits of activation, requirement space, marker criterion and optimization options. `RelabelScope::LabelsAndLimits` also covers quantity limits and converts the retained raw measures again.
- Add `ProjectionResult::relabel` (default `None`, not serialized when `None`). For a relabeled result it names the model run. Result signal: in a relabeled result, `seed`, `work_plan`, `sampling` and `evaluation_batches` describe that model run, while `elapsed_seconds` is the relabel time. `validate_projections` checks the record.
- Add `EvaluatorRegistry::declare_limit_independent_measures` and `limit_independent_measures` (default: not declared). The demo registry declares it.
- Add `JobKind::Relabel` and `XRayWorker::start_relabel`. `XRayWorker::start` rejects `JobKind::Relabel`.
- Window: new option in the Quantities of Interest tab, "Update Plot relabels the shown samples after activation [or limit] edits" (`XRayApp::set_relabel_retained_samples`, default off). With it on, an admitted edit keeps the earlier samples and shows "Plot relabeled". Any other edit, or unchanged inputs, still draws new samples.
- Stored panels with the same eligible rows now share one set of arrays (see `Projection`). With the default box, all panels share one copy of the observations. For 50,000 rows and 28 pairs, compute falls from 121 to 35 ms and commit validation from 411 to 123 ms. Values and session files are unchanged.
- Add `XRaySession::bundle_evidence` and `BundleEvidence::write`. `export_bundle` now checks freshness once per bundle. Its files are unchanged.
- The window writes Save on a separate thread, so it keeps drawing frames (84,000 rows: 0.83 s on the window thread before, under 1 ms after). Result signal: 'Save completed' appears when the thread ends, and a write failure appears then as an error status. Only one save runs at a time, and closing the window waits for a running save. New `XRayApp::save`, `XRayApp::is_saving` and `XRayApp::set_save_root`.
- `Projection` row-aligned fields are now shared `Arc` values (`samples`, `performance_deficit`, `physical_deficit`, `performance_measure`, `physical_measure`, `numeric_channels`, `batch_metadata`, `score`, the label vectors, `violated_requirement`, `source_indices`). A pair that reuses its transposed pair shares the arrays instead of copying them. Use `Arc::make_mut` to change an array. The serialized form and all values are unchanged. `validate_projections` checks shared arrays once (matrix view of 8 variables: commit validation 33 ms falls to 18 ms). `retained_numeric_bytes` counts panel rows, so it can exceed the memory of shared arrays.
- Added `compute_projections_in_parallel`, which evaluates the drawn pairs of a model projection on several threads. New parameter `workers: WorkerCount`; with `WorkerCount::ONE` (the default everywhere) it is `compute_projections`. It draws with `BuiltinProjectionSampler`: a custom sampler receives the job control and can cancel the run or use up the deadline, so it runs only in the serial loop of `compute_projections_with_sampler`. A domain with a live evaluator or sampler input observer also runs the serial loop, so the observer runs on the calling thread in serial order. The calling thread draws all samples in pair order. Each worker evaluates whole pairs with its own model instance. The calling thread then joins, labels, and reports the progress in pair order. Between two changes of the progress counts, it checks cancellation and the deadline wherever the serial loop checks them, so a cancellation or a deadline stops the run at the same pair and batch as one worker, with the same error and progress counts; a stop during the parallel evaluation, before any progress is reported, stops the run before its first pair. Work that the workers did for pairs after the stop is not counted. After a pair fails, a pair with a higher index stops before it borrows a model instance and before its next batch, so every lower pair runs to its end. With independent model instances, samples, labels, markers, records, progress counts, first errors, and panics equal those of one thread. More than one worker with the Random marker criterion is an input error. The progress counts advance only after all pairs are evaluated.
- Added `JobControl::with_progress_observer` and `ProgressObserver` (default: no observer). The observer receives a copy of the progress counts after each change, on the calculation thread, before the next check. An observer that cancels the control stops the calculation at that check, at the same place for every worker count.
- Added `XRayWorker::set_workers` and `XRayWorker::workers` (default `WorkerCount::ONE`). A model projection job with a built-in sampler and more workers makes one more model instance per thread with the registry factory; a job with a custom sampler stays serial for every worker count. Optimization, relabel, and stored-data jobs stay serial.
- Added `XRayApp::set_model_workers` (default one thread) and the command-line option `--workers N` (default 1), which sets the model and the mesh threads. `gui::run_native` now takes a `WorkerCount` for both.
- Added `XRayApp::set_mesh_workers` (default `WorkerCount::ONE`). A frame builds all changed sample meshes in a prepare pass before it draws the tiles. With more workers, and when the frame rebuilds at least 4,000 samples, these builds run on threads. The meshes and the drawn frame are the same for every count. `--workers N` and `gui::run_native` set it.
- Changed the plot meshes of the window: good dots, the white disks of opaque outlined dots, and the white disks under an emphasized class are now drawn as egui prerasterized-disc quads (4 vertices) instead of feathered polygons (16 or 32 vertices). An opaque outlined dot is a white disk 0.7 points larger below the colored dot instead of a dot with a white stroke. Result signal: only the edge pixels of these markers change, from the anti-aliasing of the atlas disc. The vertex count of a frame falls (27,000 outlined good dots: 1.41 million to 0.25 million vertices, frame about 2.5 times faster). Samples, labels, counts, and `HeadlessRenderSummary` counts do not change. Translucent outlined dots, circles above about 6.7 pixels radius, rings, crosses, and requirement markers keep their polygons.
- A frame that grows the font atlas after the plot meshes were built requests one more frame, which builds the meshes with the new atlas coordinates.
- Configuration stamps identify stored observations by a digest instead of their values. In `ConfigurationStamp::configuration` (now `XRayConfig::stamp_configuration`) and `ConfigurationStamp::numerical_configuration` (`XRayConfig::numerical_configuration`), `sample_data` is the record `{rows, design_columns, performance_columns, physical_columns, sha256}`. `sha256` is the SHA-256 digest of the four counts and the exact bits of every stored value; the digest comes from `designopt_core::Sha256`, whose test checks it against published test vectors. `XRayDomain::new` computes the digest once, and clones of the observations share it. New: `ObservationDigest`, `XRaySampleData::observation_digest`, `XRayConfig::stamp_configuration`. With 50,000 rows of 8 columns, a bound edit with a stamp takes 0.07 ms instead of 77 ms and a projection commit 46 ms instead of 115 ms; building the domain takes 37 ms instead of 4 ms, because it computes the digest (about 0.8 s in a debug build). Result signal: the stamp texts and the numerical configuration text of stored-data configurations change, also in exported sessions, in Python result dictionaries, and in diagnostic archives. Model configurations keep their texts. A session with stored observations and retained evidence that was saved before this change no longer matches its stamps, and its import fails (a projection record with `XRayError::InvalidInput`, optimization evidence with `XRayError::StaleResult`). Sessions and configuration files still hold every stored value.
- Replace `workbook::read_xray_workbook_with_data` with `workbook::read_xray_workbook_choosing_evaluator(path, choose_evaluator, evaluator_version, limits, workbook_limits)`. `choose_evaluator` receives whether the workbook has a Stored Samples sheet and returns the evaluator ID. `read_xray_workbook`, `read_xray_workbook_with_samples`, the window, and the command line read the file once for its values and its cell fills instead of twice, so both always come from the same file. Configurations are unchanged.
- Add `XRaySession::diagnostic_archive_bytes_with_compression` and `XRaySession::export_diagnostics_with_compression`, which take `designopt_io::archive::ArchiveCompression`. `diagnostic_archive_bytes` and `export_diagnostics` keep `Deflated`. `Stored` writes a larger archive faster, with bit-identical decoded arrays; a reader with a byte limit can reject a stored archive whose deflated form fits that limit.
Python (designoptrs):
- Add the keyword `compression` (`'deflated'`, the default, or `'stored'`) to `RunArchive.encode`, `RunArchive.write`, `XRaySession.diagnostic_archive_bytes`, and `XRaySession.export_diagnostics`. An unknown name raises `ValueError`. With 200,000 rows of 9 columns, `'stored'` encodes in 45 ms instead of 1,035 ms and gives 14.4 MB instead of 11.5 MB.
- The native workbook sheet supplies only the performance scoring policy, the performance weights, and `retain_history` to the box optimization options; configuration stamps with optimization options no longer contain the two removed physical scoring fields.
- Add `compute_projections_reusing(domain, evaluator, sampler, previous, seed, control)` and `reusable_pairs(domain, previous)`. After an edit of box bounds only, a pair that shows every edited variable has an unchanged sampling box. Its retained projection is copied, and only the other pairs are drawn and evaluated. The function is opt-in. Calling it declares that the model responses do not depend on the box bounds, and nothing checks this. Inadmissible edits (stored data, another domain, a relabeled result, changed declared inputs or batch size, any non-box edit, or no box edit) return an input error that names the reason.
- Add `ProjectionResult::reused: Option<ReuseRecord>` with `ReuseRecord { sources: Vec<ReuseSource { pairs, seed, numerical_configuration }> }`. It is serialized only when Some and is part of session schema 5. A pair copied several times keeps the run that drew it.
- Result signal (option on): copied pairs keep their earlier draws and labels. The evaluated pairs take other values of the seeded stream, so a seeded result differs from a full recomputation. `sampling.calls`, `sampling.returned_rows`, `evaluation_batches` and `work_plan.evaluation_count` count only the evaluated pairs, and `validate_projections` expects these reduced counts. A stateful custom sampler gets one call per evaluated pair. A reusing run is serial.
- Add `XRayWorker::start_reusing(domain, registry, previous, seed)`.
- Add the GUI option `XRayApp::set_reuse_unchanged_projections(bool)`, default false, with a checkbox in the Design Variables tab. When it is on, the status names the kept pairs.
- `relabel_scope`/`relabel_projections` now refuse a result with copied pairs (new input error: "the retained projections copy pairs of earlier runs; Update Plot draws new samples").
- Interface change: `Projection` is now `{ pair, performance_active, rows: PanelRows }`. `PanelRows::Sampled(PanelArrays)` holds the row-aligned arrays of a model panel; these are the former `Projection` fields without `source_indices`. `PanelRows::Stored(StoredRows { source_indices, source })` holds only the source row indices of a stored panel into one shared `StoredEvaluation`, which holds the observations, raw deficits, labels, rejection flags and markers of every stored row. No stored panel copies a row, also after a box narrowing.
- Add the row methods `Projection::{len, is_empty, source_indices, coordinate, sample_row, performance_deficit_row, physical_deficit_row, performance_measure_row, physical_measure_row, has_performance_measure, has_physical_measure, row_labels, arrays}`, `RowLabels`, `StoredEvaluation::row_labels` and `ProjectionResult::stored_evaluation()`. `Projection` is now Serialize only; `ProjectionResult` keeps Serialize and Deserialize.
- File format change: portable sessions move to schema 5. The stored observations are written once (in the session configuration), the shared deficits and labels once (`stored_evaluation`), and each stored panel as its source indices. Schema 4 files are rejected, with no compatibility path.
- Result signal: `validate_projections` checks the shared evaluation once and the indices of each stored panel. A stored record whose panels do not share one evaluation is rejected with the new error "stored panels must share one stored evaluation". The rows, labels, markers, CSV and SVG are unchanged.
- Result signal: `compute_stored_trim` and the stored optimization job check the job control at the start of every trimming pass. A cancelled or expired stored trim now stops inside the trimmer, at its next pass, instead of after its last pass. It returns the same `Cancelled` or `DeadlineExceeded` error. An uninterrupted trim keeps its box, pass count and completeness flag.
- Model projections label their raw deficits by move, with no deficit copy when every quantity is active and only the masked performance copy otherwise. Labels and markers are unchanged.

### Box lines and slider handles follow the pointer at once

- A press on a box line or a slider handle grabs it, so it follows the first move. Before, egui started the drag only
  after the pointer moved 6 points, because a press on an area that also senses clicks could still be a click.
  The line then stood still and jumped.
- A line drag moves the bound at the start of a frame, before any panel draws, so every plot, slider, and field shows the
  new bound in the frame of the move. Before, the edit applied after the plots drew, so they showed the bound one pointer
  move behind, and a pause of the pointer kept that lag until the next input.
- A frame that applies an edit from a slider or a field asks for one more frame at once, so the plots show it without
  waiting for the next input.
- A box line keeps its distance to the pointer from the press, so the grab does not move it. A press and release without a
  move changes no bound and keeps the samples current. The release ends the drag, so the next press cannot continue it.
  When the plots move during a drag, for example when `I` hides the inputs or the window size changes, the window draws
  one more frame with the new plot area. The line returns under the pointer, and the drag goes on.
- A last move that arrives with the release stays in the Undo step of its drag.

### Larger plots take an exact number of plots per row

- With Larger plots, the toolbar shows **Plots per row**, which sets the exact column count. The plots fill the panel
  width, so fewer plots per row give larger plots. Before, Larger plots sized the plots so that two rows filled the
  visible height, and Max per row could only lower the resulting count, which showed as `Max per row 4 (2 shown)`.
- **Auto columns** of Larger plots keeps that earlier rule: two whole rows fill the visible height. It is the start
  state. A plot keeps at least 220 points of width, so a narrow panel holds fewer plots per row, and `(N fit)` then
  follows the field.
- Max per row, the workbook option `maximum_number_of_plots_per_row`, now applies only to Fit all. Add
  `XRayApp::set_larger_plots_per_row`.

### The notice line above the plots never moves them

- The first edit after an update showed the historical-samples banner, and every plot moved by one point. The banner held
  an Update Plot button, and `Ui::put` moved the layout cursor to the bottom edge of that button. The Show legend and
  Clear emphasis buttons of the line moved the plots in the same way. The buttons of the line now stand in a child `Ui`
  that does not move the cursor, so the line keeps its height and the plots keep their places.
- The historical banner no longer holds an Update Plot button. The command row below the plots and the `U` key update the
  plots.

### Bound edits with stored observations

- Clones of `XRaySampleData` share their observations, so a copy of a stored configuration copies no row.
- `XRayDomain::replace_config` no longer builds the configuration texts. The first stamp of an installed configuration
  builds them. When both configurations share their observations, the revision check serializes the numerical fields
  without the observations. The result is the same as a comparison of the complete numerical texts. Other configurations
  compare the complete numerical texts, as before. Each edit still validates every stored row.
- Add `XRayDomain::stamp_matches`. It gives the result of `stamp()? == *stamp` and copies no text. A stamp of another
  revision cannot match, so the check then builds no text. `XRaySession::projections_current`,
  `XRaySession::optimization_current`, and `XRayDomain::configuration_status` use this check.
- Before, the time of a bound edit grew with the number of stored rows, because each edit serialized every row twice.
  With 200,000 rows, an edit took about four times as long as with 50,000 rows, so a drag of a box line updated about
  four times less often.
  The current, historical, and stale results are the same.

### Workbook cell values mean the same in DesignOptPy and DesignOptRs (breaking)

- `physical_feasibility_columns` uses the shared spreadsheet literal grammar, as in DesignOptPy: one name, such as `'mass'`,
  or a one-row or one-column cell of names, such as `{'mass','cost'}`. A blank value, `[]`, and `{}` mean no names. The JSON
  list `["mass","cost"]` now fails. `configuration_workbook` writes `{'mass','cost'}`, or `{}` without physical columns,
  instead of a JSON list, so DesignOptPy reads the same names.
- `optimization_options` is a name-value cell with the box batch-table column names, as in DesignOptPy: one row of
  alternating names and values, or rows of two entries, such as `{'trimming_slack',0.25;'maximum_trimming_passes',Inf}`.
  Its values follow the batch-table cell rules of `designopt_sso::batch`. The JSON object of Rust field paths, such as
  `{"trimming": {"slack": 0.25}}`, now fails. A key that is not a box column also fails.
  Unset keys keep the source defaults: `BoxSsoOptions::default()` for a model, and reduced passes with a 200-pass cap for
  stored observations. `configuration_workbook` writes an `optimization_options` row in this form when the configuration
  holds optimization options or a requirement space other than `Omega2`. For these options, the `Native Configuration`
  sheet keeps only the scoring policies, the weights, and `retain_history`.
- The key `requirement_space` of `optimization_options` sets `XRayConfig::requirement_space`, as the same key sets the
  requirement space of the optimization in DesignOptPy. Without the key, the requirement space is `Omega2`. The
  `Native Configuration` sheet no longer supplies it, and `configuration_workbook` writes it in the `optimization_options` cell.
- The shared Other Options take their values only from the `Other Options` sheet. A blank or absent row gives the default,
  as in DesignOptPy, also when the `Native Configuration` sheet holds another value. That sheet keeps only the native settings.
- Other Options values are read with the shared spreadsheet literal grammar first, and then checked with the DesignOptPy
  rules. A Boolean is a Boolean cell, the number 0 or 1, or the text `true` or `false`, also when quoted.
  `marker_colors_criterion` and `initial_view` ignore surrounding white space and ASCII letter case. A quoted empty
  `initial_view` gives `normal`, and a quoted empty `number_samples_per_plot` gives the automatic count. `[ ]` means no value,
  as `[]` does. Text with unbalanced quotes now fails. The count options accept a decimal comma, so `monitor` `2,0` is 2.
- Number text in the five X-Ray sheets uses the number token of the shared spreadsheet literal grammar after the
  decimal-comma replacement, as in DesignOptPy. `INF` and `1d3` are now numbers. The text `nan` means not given, as a
  blank cell does: a blank solution bound takes its default, and a blank critical value removes that side. Before, `nan`
  failed. A numeric cell with NaN still fails. A decimal that overflows to infinity, such as `1e999`, now fails.
- A blank solution bound uses the interpolation rule of `DesignBox::interpolate`, as in DesignOptPy. Some default bounds
  change in the last bit. For the interval [0.3, 0.9], the default lower bound is 0.45 instead of 0.44999999999999996.
- Violation colors given by the letters `y`, `c`, and `m` use the Matplotlib values (0.75 per channel), as in DesignOptPy.
  A three-component color must be a numeric literal, such as `[1 0 0]`; bare and parenthesized triples now fail.
  One-letter codes are lowercase. A `#` color needs six hexadecimal digits; before, `#+f0000` passed.
- The optional `Active` column of `Quantities of Interest` uses the same Boolean rule as the Other Options.
- Add `XRayConfig::DEFAULT_SAMPLES_PER_PAIR` (3000), the default and automatic count of samples per projection pair.

### Workbook option names are exact (breaking)

- The `Other Options` reader compares option names exactly. The names are `number_samples_per_plot`, `monitor`,
  `maximum_number_of_plots_per_row`, `marker_colors_criterion`, `initial_view`, `reuse_transposed_pair_samples`,
  `physical_feasibility_columns`, and `optimization_options`, shared with DesignOptPy, and the native `batch_size` and
  `retain_raw_measures`. The spaced and capitalized names, such as `Monitor` and `Initial View`, and the aliases
  `Samples Per Pair`, `Maximum Evaluation Batch Size`, and `Marker Criterion` now fail. Sheet names and column headings keep
  their normalized lookup.
- The reader checks the name before the value. An unknown or repeated name fails even when its value is blank. Before, a blank
  unknown row passed. A row whose name cell is blank or only white space is still ignored. A value `[]` now means no value.
- `configuration_workbook` writes the snake_case names and no longer writes a `batch_size` row. The `Native Configuration`
  sheet keeps `batch_size`, and the reader reads that sheet first, so no value is lost.
- The two crash workbook copies use `number_samples_per_plot`, `monitor`, and `maximum_number_of_plots_per_row` in
  `Other Options`. Their values (1000, 2, and 4) and every other cell do not change. The test now checks these three values.

### Stored projection performance

- A stored projection request validates the stored arrays once and selects the rows of each pair once. Before, it validated the arrays and selected the rows twice per pair: once for the work plan and once for the panel.
- `XRayDomain` serializes an installed configuration at most once, at its first stamp, and later stamps copy the text. Before, each stamp serialized the complete configuration twice, with every stored observation, and a request takes two stamps. The domain now keeps both texts in memory.
- Panel matrices copy their rows directly instead of through `ndarray::select`, which builds one view per row.
- The results are the same. On the 50,000-row, 28-pair benchmark, the median of one recomputation fell to about a quarter of its former time (ratio 0.26).

### Native window

- The window has a new layout: tabs on the left, square projections with one legend tile on the right, and the status row below. A light color scheme replaces the dark one.
- One range slider per variable replaces the separate lower and upper sliders. Its track spans the design space. The earlier sliders took their range from the other bound, so moving one handle moved the other handle on the screen.
- Fields on the tabs replace the configuration editor window, and they apply each value when you leave the field. The Settings tab holds the other options. Applying it no longer starts an update.
- Scrolling replaces projection and variable pagination. `GuiRenderLimits` and `XRayApp::render_limits` are removed.
- A click selects a sample only on the Values from Plot tab. On the other tabs, a press can only start a line drag.
- Black lines show the box of the shown samples, and blue lines show the current box.
- Optimize now also updates the projections of its new box.
- Save writes to a new timestamped folder below the save path, which defaults to `RESULTS/XRay`.
- The sample markers are converted to triangles once, so hovering and dragging no longer convert them in every frame.
- The valid category uses a darker green in the GUI and the SVG export, because the light background needs more contrast.
- Add `SelectedSample::response_states`.

### Projection views and sample reuse

- Add `ProjectionView` and `XRayConfig::projection_view`. `Matrix` plots every ordered pair, one row per design variable on the vertical axis; `Normal`, the default, keeps `desired_pairs`. `XRayConfig::projection_pairs` returns the pairs of the view. Settings, Projection pairs, switches the view, and the workbook option `initial_view` selects it at the start.
- Add `XRayConfig::reuse_samples_of_equivalent_pairs`, on by default. A pair of the same two variables as an earlier pair, in the swapped axis order, copies its samples and evaluations, so it costs no model evaluation. This changes the random draws of those later pairs. `XRayWorkPlan::evaluation_count` counts only the evaluated pairs. The workbook option is `reuse_transposed_pair_samples`. Both workbook option names match DesignOptPy. `XRayConfig::sample_sources` names the source pair of each reused pair.
- The numerical identity holds the pairs of the view, so switching between a matrix view and an equal normal pair list keeps the samples current. Sample reuse enters the identity only when equivalent pairs exist.

### Native window layout and legibility

- The plot header holds **Fit all** and **Larger plots** (`L`), **Max per row** with the shown column count, **Auto columns**, **Dense markers**, and **Display**. Display sets the plot text size, the marker size and opacity, and the white outline of good dots. The outline is automatic: on for at most 5000 samples per projection. All of these change only the display.
- Larger plots show two whole rows, scroll by rows, and keep the legend in a fixed column. An **All projections** list below that legend, and below the legend of an enlarged projection, opens or scrolls to a projection.
- The legend has check boxes, a marker shape per class (dots, rings, crosses, and five open violation shapes), labelled explanation lines, and **Hide**. A legend row under the pointer or the keyboard focus fades the other samples in every plot; `Ctrl+click` keeps that emphasis until **Clear emphasis**. Nothing is removed, and no count changes.
- Values from Plot counts the samples of the selected projection per legend class, with shares and bars; a row emphasizes its class.
- Hide inputs turns on Auto columns while the tabs are hidden, unless the user made a column choice in the session.
- Fit all can place the legend in a band below the grid when that gives larger plots. A bar icon on each tile opens a pinned class table, which follows its tile and closes with Escape or a click elsewhere. The free-width suggestion ends once the user uses Auto columns or Larger plots.
- While a plot update runs, the running banner names the requested samples per projection.
- A narrow panel shows the tabs in two columns.
- A limited search shows `Convergence was not established.` in the warning color and a `Not converged` mark; a click on the status caption opens the optimization result.
- Tiles have no title and no count line: the axis labels name the plot, and the class table of the bar icon holds its counts. Large tiles draw markers up to a quarter larger.
- The status field has a caption column, a **History** menu, and an outcome line above smaller details. An optimization outcome states what its stopping reason implies, for example `Convergence was not established.` Progress states the percentage of evaluated model rows.
- The freshness notice is a button: a click or Enter keeps its explanation open. Stored data reads `Rows match the current inputs`.
- During a job, the tab fields have a gray fill, state on hover why they are locked, and a lock note says how to stop the job. **Cancel** has the accent color.
- Post-processing shows the meaning of the stopping reason, rounds the box table to four significant digits, and copies the exact interval on a click. Long tabs show **Go to** section links.
- A rejected field shows a one-line note in its panel title; the hover text and the status field hold the whole message.
- All tabs share one side panel width, so a tab change never moves the plots.
- The file browser has breadcrumbs, named places, typed-name selection, natural name order, and keyboard keys. A long folder path shows its start and end while its field has no focus.
- A field with a long exact value states its four-digit form on hover.

### Agreement with DesignOptPy

- The default violation color is red. `read_xray_workbook` reads a blank color cell from its fill, including `rgb`, `indexed`, and tinted `theme` colors.
- The GUI enables Optimize for stored data. A worker `JobKind::Optimization` job on stored rows returns `JobResult::StoredTrim`, and `XRaySession::commit_stored_trim` installs its box.
- A partial workbook `Optimization Options` record overlays the defaults of its source, so a stored source keeps reduced passes and the 200-pass cap for unset keys.
- The CSV guard also covers leading spaces and line feeds.

### Rust audit remediation: X-Ray

- Conversion of measures rejects positive infinity in every column, also without an upper limit. A stored or model row that returns positive infinity is now rejected, never good or valid. Results can change for quantities without an upper limit.
- Add `XRayDomain::from_stored_data`, `StoredDataOptions`, and `OKABE_ITO`. Defaults follow the DesignOptPy stored-data domain.
- Projection pairs follow variable names when a replacement reorders or removes variables.
- Add `read_xray_workbook_with_samples`, `has_stored_samples`, and `designopt_io::workbook::read_xlsx_without_sheets`. The Stored Samples sheet stays unread when replacement rows exist.
- `XRayConfig::optimization_options` is `Option<BoxSsoOptions>`. Stored trimming uses it when set. `XRayConfig::requirement_space` is the only requirement space: options with another value fail validation.
  Add `XRayConfig::effective_optimization_options`.
- `trim_stored_box` scores with the requirement space of its options, not a fixed `Omega2`.
- The deadline and the evaluation batch size no longer change the numerical configuration, so editing them keeps evidence current.
- The built-in sampler ID `latin_hypercube` is now `latin-hypercube`. Add `BuiltinSampler`.
- Draw physical infeasibility, violation, rejection, and valid status as independent layers in the GUI and the SVG export.
- The native GUI opens stored sources: `Data points: N`, a point count per plot, `Stored response`, `Rejected row`, and a manual Update Plot. Format `gui.rs`.
- CSV cells that start like a spreadsheet formula carry an apostrophe prefix.
- The command line opens a stored workbook without `--evaluator`, and opens stored sources in the GUI and `--render-check`.
- Remove the model-work ledger entry from the diagnostic archive together with the `designopt-sso` field.

- Add named, immutable stored observations and data-only two-variable projections.
  Retain original row indices, unequal or empty panels, and zero evaluator/sampler work.
  Store the full source in version 4 portable sessions and validate imported row provenance.
- Add observed-only box trimming with reduced passes and a 200-pass default cap.
  Preserve native greedy trimming arithmetic and report actual row and search-completeness evidence.
  Unsampled designs remain untested. The operation does not install bounds implicitly.
- Read and write real `Stored Samples` workbook columns with exact names and optional physical responses.
  Keep native structural limits on every loaded sheet; data replacement does not bypass file preflight.
- Remove the constant `hard_deadline_enforced` field from projection and optimization plans.
  Add projection `source_mode` and `per_pair_counts`. Deadline behavior remains cooperative.

### Request admission and evidence

- Keep configurations editable above request admission.
  Limit each projection request to two million total samples before worker submission.
- Retain raw normalized primary deficits. Apply activation only to performance decisions and keep physical deficits mandatory.
  Remove duplicate raw-deficit fields without aliases.
- Add exact projection work plans, capped optimization row bounds, typed numeric channel bytes, and complete in-memory batch metadata.
- Move portable sessions to schema 3 and reject older schemas.
  Preserve portable availability declarations without serializing opaque callback objects.

### Independent resource controls

- Reduce XRayResourceLimits to its cooperative deadline, defaulting to one hour.
  Remove execution, output-byte, and per-panel sample caps without aliases.
- Add separate 200 MiB portable-session input limits and use ArchiveLimits for diagnostic readers.
  Keep workbook input limits and failed-bundle cleanup independent.
- Retain four-panel default pagination and explicit cooperative-deadline documentation.

## Worker completion — 2026-10-23

- Add `JobCompletion` and `XRayWorker::poll_completion` with independent job and final-progress results.
- Capture final counts and elapsed time in the worker, excluding delayed polling time.
- Preserve actual returned work after cancellation, evaluator errors, and caught evaluator panics.
- Keep result-only `poll` behavior and worker ownership until the finished thread is joined.
- Report unavailable final progress explicitly after progress-lock or uncaught shutdown failures.

## Continuation — 2026-10-22

- Add selectable projection samplers, versioned numerical options, and native uniform and Latin-hypercube policies.
- Validate all returned sample rows, coordinates, and mixed projection/solution bounds before model work.
- Preserve actual sampler calls and optional predictor work without replacing unavailable counts with zero.
- Preserve numerical currentness, selection, and exports after display-only edits. Render current labels and colors.
- Add optional live evaluator/sampler input declarations, explicit verification status, and input-aware snapshot factories.
- Exclude undeclared counters and caches from numerical freshness. Detect declared coefficient and signed-zero changes.
- Extend cooperative deadline checks to sampler and configuration-observer returns while preserving worker ownership.
- Version portable sessions as schema 2. Preserve producing declarations and mark detached observations unverifiable.
- Retain historical evidence when read-time resource limits differ. Preserve input stamps in native diagnostic archives.

## 0.1.0 — 2026-10-22

- Add a standalone Rust Box X-Ray domain, session, projection, and box SSO workflow.
- Add native mutable measure and deficit evaluator adapters and a typed compiled-model registry.
- Preserve two-variable design-space sampling and other-variable solution-box sampling.
- Preserve raw measures, effective and raw deficits, requirement labels, rejection signals, and seeded provenance.
- Add configuration freshness checks, cached nearest-sample selection, and atomic result commits.
- Add one-worker background execution with cooperative cancellation, deadlines, and actual progress counts.
- Add native CSV, colored SVG, versioned JSON session, and workbook configuration import/export.
- Add optional egui/eframe desktop controls and window-free rendering qualification.
- Add the compiled three-variable sphere/sum demo and command-line launcher.
- Accept shipped crash-workbook monitor and maximum-column options with native monitor planning and responsive grid layout.
- Add exact retained SSO diagnostic archives, explicit unavailable fields, historical provenance, and overwrite refusal.
- State limits for hidden model state, in-process cancellation, workbook formatting, and portable optimization diagnostics.
