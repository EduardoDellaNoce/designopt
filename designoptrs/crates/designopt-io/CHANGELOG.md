# Changes

## Unreleased

### Staged outputs retry a short Windows refusal

- `staged_output_files` replaces each destination, and its rollback restores each backup, through
  `designopt_core::rename_staged`. On Windows, a rename that fails with the access-denied error or the sharing
  violation, for example while a virus scanner holds a staged file open, is tried again for up to 1.91 s; then the error
  of the last attempt is returned as before. Other systems and other errors keep the single rename. Before, one such
  refusal made the publication fail. `staged_output_files_with_replacer` keeps the injected replacement unchanged; only
  its rollback retries. Limit: a refusal that lasts longer still fails, about 2 s later than before. Result signal: none.

### In-memory XLSX encoding

- Add `workbook::encode_xlsx(data, limits) -> Result<Vec<u8>>`: the checks and the encoding of `write_xlsx`, without
  the file write. `write_xlsx` now calls it and writes the bytes; its output, checks, and errors do not change.
  X-Ray uses it to write a results workbook into a file that it creates exclusively. Result signal: none.

### OpenDocument workbook input (breaking)

- **Breaking:** rename `read_xlsx` to `read_workbook`, `read_xlsx_without_sheets` to `read_workbook_without_sheets`,
  `read_xlsx_sheet` to `read_workbook_sheet`, and `read_xlsx_with_cell_fills` to `read_workbook_with_cell_fills`,
  without aliases. Each reader now reads two formats, so a name of one format would be wrong. `read_cell_fills` keeps
  its name. The signatures, inputs, outputs, and XLSX behavior do not change. Update a call by its new name.
- Read OpenDocument spreadsheets (`.ods`). Every workbook reader selects the format from the suffix: `.ods` in any
  letter case is OpenDocument, every other path stays Office Open XML. `read_workbook_model_data` follows the same
  rule. `.ots` and `.fods` are not read, and `write_xlsx` still writes XLSX only. calamine 0.37, already a dependency,
  parses the file; DesignOptPy uses the same calamine version through python-calamine 0.9.1.
- Add a bounded OpenDocument preflight before the parse, on the same bytes: the ZIP limits and the expansion of every
  entry, the exact `mimetype`, the manifest and content members, no encryption, no document type, well-formed
  XML 1.0 (one root element, the declaration at the start, and the syntax of every piece of markup, with the name
  classes of XML 1.0 Appendix B and without namespace processing, as the XML parser of DesignOptPy; every part must
  be UTF-8 text, and a declared encoding must be UTF-8, or, for a part of ASCII bytes only, an ASCII-compatible
  encoding that DesignOptPy knows under any of its Python aliases, such as `UTF8`, `US-ASCII`, `ISO-8859-1`, or
  `macintosh`; not the Windows-only `mbcs` and `oem`, nor `hz` and the two `unicode_escape` codecs), a scan of `content.xml` that counts repeated rows and
  cells, the grid rule (no occupied position at row 1,048,576 or column 16,384 or later, because calamine would
  drop it silently), `max_rows` and `max_columns` per sheet, the sum of the sheet rectangles against `max_cells`,
  and the cell text and the total text, formula copies included. The format messages are shared with DesignOptPy.
  New limit messages: `workbook sheets exceed max_cells together` and `workbook text exceeds zip.max_total_bytes`.
- An OpenDocument error result (`calcext:value-type="error"`) reads as `CellValue::Error` with its text, an empty text
  as `Empty`, and the background color of a cell style chain as a `read_cell_fills` entry. A number or Boolean error
  result gets the DesignOptPy text, such as `1.0` or `True`. A date or time error result gets the Python text of the
  value that python-calamine converts, such as `2024-01-02 03:04:05` for `2024-01-02T03:04:05` and `03:04:05` for
  `PT03H04M05S`; a text that it cannot convert stays as it is.
  Result signal: none for XLSX files; `.ods` files were rejected by the XLSX preflight before.
- Add the reference-vector tests `opendocument_cells_follow_the_python_reference_vector`,
  `opendocument_model_workbook_follows_the_python_reference_vector`, and the private
  `opendocument_scan_follows_the_python_reference_vector`, with the files `G332-opendocument-cells.json` and
  `G332-opendocument-readers.json`, and the tests `opendocument_preflight_bounds_repeats_and_text_before_parsing`,
  `unreadable_opendocument_archive_gives_the_shared_message`, `malformed_opendocument_xml_gives_the_shared_message`,
  and `nontext_opendocument_error_cells_read_as_the_python_text`.

### Workbook import row diagnostics (P15)

- Add the `WorkbookModelData` methods `invalid_design_rows`, `invalid_measure_rows`, `complete_rows`,
  `invalid_design_rows_by_column`, and `invalid_measure_rows_by_column`. They return ascending zero-based data-row
  indices that skip the header row: the rows with a NaN or infinite design or measure value, the rows finite in every
  column, and the nonfinite rows of each column in name order. They read the matrices on each call, so they cannot
  disagree with them. The matrices, names, limits, and errors of the reader do not change.
- Add the reference-vector test `workbook_import_reports_invalid_and_complete_data_rows` and the fixture note
  `tests/data/SOURCE-LICENSE.txt`.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- Add `ArchiveCompression` and `encode_archive_with_compression` and `write_archive_with_compression`, so a run archive can store entries without compression. Deflate stays the default for `encode_archive` and `write_archive`. A stored archive is faster to write and larger: on a 48 MB sampled run it took 0.09 s instead of 2.1 s and was 20 percent larger. The compressed-size limit applies to the stored size, so the encoder can reject a stored archive whose deflated form fits.
- Write run-archive arrays in chunks of 8,192 values instead of one 8-byte write per value, and reserve the known entry size when decoding. Result signal: decoded arrays are bit-identical, but the deflated archive bytes differ and were slightly smaller in every case tested (0.1 to 13 percent). Near `max_file_bytes`, accept or reject can change. Encoding a 48 MB run fell from 7.6 s to 2.1 s.
- `write_xlsx` no longer inflates and scans its own output. It checks the ZIP limits from the ZIP directory, and counts one cell for each sheet without written cells, as the reader does. Accept and reject decisions and error texts are unchanged. Writing a one-million-cell sheet saves up to 0.8 s of 2.8 s.
- Read numerical CSV fields directly from a reused record, and format written numbers into one reused buffer, without a String per cell. Results, written bytes and error priority are unchanged. A 100,000 x 10 table reads 2.7 times and writes 2.1 times faster.

- The invalid-input error for an unknown workbook cell marker names DesignOptRs instead of DesignOpt:
  `unknown DesignOptRs workbook cell marker`. Only the message text changes.
- Add `workbook::read_cell_fills`: the resolved fill color of each cell of one worksheet, from `rgb`, `indexed`, and tinted `theme` colors.
- Add `read_xlsx_sheet(path, limits, SheetSelection::{First, Named})`, which decodes only one sheet after the same file-level preflight.
- Add `workbook::read_xlsx_with_cell_fills` and the type `workbook::CellFills`. The reader returns the values of `read_xlsx_without_sheets` and the fills of one sheet from one read of the file. Its errors keep the order of the two separate readers. `read_cell_fills` returns `CellFills`, the same map type as before.

## 0.1.0 - 2026-10-22

- Add bounded spreadsheet literal parsing and typed literal formatting without expression execution.
- Add paired training-workbook imports with explicit response column ordering and missing-value preservation.
- Add staged native export batches with bounded backups and handled-failure rollback.
- Promote the cached native `tempfile` dependency for production staging paths.

- Add schema-1 bounded run archives with typed metadata and bit-exact numerical arrays.
- Add bounded native XLSX reading and writing through typed cell tables.
- Check ZIP names, expanded sizes, XML dimensions, and shared-string allocation hints before workbook parsing.
- Add bounded literal CSV tables and optional numerical CSV tables.
- Retain missing cells separately from zero and explicit nonfinite numerical values.
