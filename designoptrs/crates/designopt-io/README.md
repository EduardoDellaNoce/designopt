# Native numerical input and output

`designopt-io` reads and writes run archives, XLSX cell tables, and comma-separated value (CSV) tables.
It also reads OpenDocument spreadsheet (ODS) cell tables.
It uses Rust libraries. It does not start Python, Excel, or a browser.
Every entry point returns `designopt_core::Result` and reports invalid input separately from file failures.

## Spreadsheet values and paired training data

`literals::parse_spreadsheet_value(text, &LiteralLimits)` reads a restricted data grammar.
`SpreadsheetValue` contains `Number`, `Bool`, `Text`, `Matrix(Array2<f64>)`, or rectangular `Cells` rows.
Numbers accept decimal syntax, `e`/`d` exponents, NaN, and signed infinity.
Booleans accept `true` or `false`, without case sensitivity.
Matching single or double quotes enclose text. Doubled internal quotes represent one quote.
Numeric matrices use spaces or commas between columns and semicolons between rows.
Cell arrays use top-level commas and semicolons. Nested matrices and cell arrays retain their shape.
`[]` gives a 0-by-0 matrix. `{}` gives an empty cell array.
Unknown plain text retains its original whitespace. Whitespace-only text becomes empty text.
The parser never evaluates expressions, names, functions, or scripts.
Malformed containers, nonnumeric matrix entries, and unequal row widths return errors.

Default bounds allow one million UTF-8 bytes, depth 32, and 100000 scalar elements per literal.
Every descendant shares the scalar allowance. Empty containers consume text/depth bounds but no scalar allowance.
Depth starts at zero and cannot exceed 128, even with custom limits.
Decimal overflow can produce signed infinity, following floating-point parsing.
This differs from numerical CSV, which requires explicit infinity tokens.
`format_spreadsheet_value(&value, &limits)` writes the same grammar under shared output limits.
It always quotes text, including empty text and numeric-looking text.
It rejects empty matrix shapes other than 0-by-0 because the grammar cannot retain those shapes.
Use run archives for those shapes and for floating-point bit identity.
Raw blank cells and quoted empty text are distinct. Callers own inheritance rules for blank configuration cells.

`model_data::read_workbook_model_data(path, quantity_columns, has_header, &WorkbookLimits)` imports paired training samples
from an XLSX or ODS workbook, with the format rule of the workbook readers.
`workbook_model_data(&WorkbookData, ...)` converts an existing typed workbook with the same limits.
One sheet uses unique zero-based response columns in the requested order.
Remaining columns become design variables in original order.
Two sheets contain designs then responses. Their sample counts must match.
Column selection is ignored in two-sheet mode, but duplicate and oversized selectors remain invalid.
`WorkbookModelData` returns design/response arrays and their column names.
An explicit `has_header` flag selects first-row names. Missing names become `Column1`, `Column2`, and so on.
Booleans become 0 or 1. Numeric cells and parseable numerical text retain their values.
Empty, date, error, and unparseable cells become NaN. Short rows remain aligned and use NaN padding.
Trailing wholly empty rows are removed. Header-only sheets retain their column count with zero samples.
These numerical import rules do not change the lossless typed-cell workbook API.

`WorkbookModelData` also reports row diagnostics of the converted values. Each method returns ascending zero-based
data-row indices that skip the header row. `invalid_design_rows()` and `invalid_measure_rows()` return the rows with at
least one NaN or infinite value. `complete_rows()` returns the rows finite in every design and measure column.
`invalid_design_rows_by_column()` and `invalid_measure_rows_by_column()` return one list per column, in name order.
The methods read the matrices and never change them. NaN and infinity stay in the matrices for inspection.
Complete-case filtering, which keeps only the complete rows, is the job of the model fit.

## Staged output batches

`outputs::staged_output_files(destinations, &OutputLimits, write)` supplies temporary sibling paths to a callback.
Each path retains its destination extension. Write completed SVG, CSV, archive, or XLSX files to those paths.
A successful callback publishes the completed batch. A callback error leaves previous destination bytes untouched.
Before publication, bounded backups retain existing destination bytes.
A handled replacement failure restores previous outputs and removes newly created outputs.
Cleanup failures are reported. A failed rollback names retained backups for manual recovery.
`staged_output_files_with_replacer` supports controlled filesystem failures through an injected atomic single-file replacer.
Rollback always uses native filesystem replacement.

Defaults allow 256 destinations, 128 MiB of completed outputs, and 128 MiB of existing backups.
Destinations must be distinct regular files or absent. Symbolic links and directories are rejected.
Missing parent directories are created. Paths belong to the caller; this API does not consume archive entry names.
Callers must prevent concurrent writers. Readers can observe intermediate replacements.
This mechanism does not provide process-crash recovery, locking, or metadata-preserving rollback.

## Run archives

Use `archive::{RunArchive, NumericArray, MetadataValue, ArchiveLimits}`.
Call `write_archive(path, &run, &limits)` or `read_archive(path, &limits)`.
Use `encode_archive` and `decode_archive` for in-memory ZIP bytes.

The writers deflate every entry by default.
`encode_archive_with_compression` and `write_archive_with_compression` accept `ArchiveCompression::Stored`.
A stored archive is faster to write and larger. The reader accepts both methods.
Deflate shrinks uniformly sampled coordinates only slightly, because their mantissa bits look random.
It shrinks 0/1 labels and deficit columns with many infinite values much more.
The `max_file_bytes` limit applies to the stored size, so a stored archive reaches it sooner.

Schema 1 contains exactly one `manifest.json` and the numerical arrays it declares.
Each array has type `f64-le`, a shape, and an `arrays/NAME.f64le` entry.
Values use row-major order and little-endian double-precision bytes.
This preserves every floating-point bit pattern, including NaN payloads and signed zero.
A zero dimension denotes an empty array. An empty shape denotes a scalar.

Metadata uses explicit tags for missing values, Booleans, signed integers, unsigned integers, numbers, and text.
Numerical metadata distinguishes finite values, NaN, positive infinity, and negative infinity.
Use numerical arrays when NaN payload bits matter.
Unknown manifest fields, unsupported types, and unsupported schemas return errors.

The reader checks compressed bytes, entry counts, expanded lengths, array shapes, and manifest size.
It rejects duplicate ZIP names, symbolic links, absolute paths, backslashes, drive syntax, and parent traversal.
It never extracts entries onto the filesystem.
The reader bounds the central-directory entry count before opening the ZIP parser.
Multi-disk and ZIP64 containers are rejected. The configured default byte limits do not need ZIP64 addressing.
Array names accept ASCII letters, digits, underscores, and hyphens.

Default limits allow 64 MiB compressed input, 64 MiB per expanded entry, and 128 MiB expanded total.
They allow 256 entries, 128 arrays, 1024 metadata items, and a 1 MiB manifest.
Callers can change these bounds. Zero bounds and invalid bounds return errors.

```rust
use designopt_io::archive::{ArchiveLimits, NumericArray, RunArchive, encode_archive, decode_archive};

let mut run = RunArchive::default();
run.arrays.insert("history".into(), NumericArray::new(vec![3], vec![1.0, f64::NAN, f64::INFINITY])?);
let bytes = encode_archive(&run, &ArchiveLimits::default())?;
let restored = decode_archive(&bytes, &ArchiveLimits::default())?;
assert!(restored.arrays["history"].values[1].is_nan());
# Ok::<(), designopt_core::DesignOptError>(())
```

## XLSX and ODS workbooks

Use `workbook::{CellValue, Sheet, WorkbookData, WorkbookLimits, read_workbook, write_xlsx}`.
Format rule: every reader selects the format from the file suffix.
A path whose suffix is `.ods` in any letter case is an OpenDocument spreadsheet.
Every other path is an Office Open XML workbook (`.xlsx`, `.xlsm`, `.xltx`, `.xltm`).
`.ots` templates and `.fods` flat XML files are not read. The writer writes XLSX only.
`WorkbookData { sheets }` retains sheet order.
`Sheet { name, rows }` uses nested row vectors from cell A1.
`CellValue` contains `Empty`, `Number(f64)`, `Text(String)`, `Bool(bool)`, `Error(String)`, or `DateTime(String)`.
Leading blanks keep their positions. Trailing blank rows and columns are omitted when reading.
Missing cells remain `Empty`. They do not become zero or NaN.

`read_workbook_sheet(path, &limits, SheetSelection::First)` or `SheetSelection::Named(name)` decodes one sheet only.
It returns `None` when no sheet matches. The file-level preflight still inspects every entry or sheet.
The other sheets are not decoded, so their per-sheet and retained-text limits do not apply.
`read_workbook_without_sheets` instead names the sheets to leave unread.
`read_cell_fills` reads the fill color of each cell of one sheet as a `CellFills` map.
`read_workbook_with_cell_fills` returns the values of `read_workbook_without_sheets` and the fills of one sheet from one read of the file.
Its errors keep the order of the two separate readers.
For an `.ods` file, the preflight also checks `styles.xml` when the fill sheet exists, so that error comes first.
The four readers were named `read_xlsx`, `read_xlsx_without_sheets`, `read_xlsx_sheet`, and `read_xlsx_with_cell_fills`.
They read both formats now, so a name of one format would be wrong. `read_cell_fills` keeps its name.

The reader uses [calamine](https://docs.rs/calamine/0.37.0/calamine/).
The writer uses [rust_xlsxwriter](https://docs.rs/rust_xlsxwriter/0.101.0/rust_xlsxwriter/).
`encode_xlsx(&data, &limits)` returns the bytes that `write_xlsx` writes, with the same checks.
A caller that must not replace an existing file can then store the bytes in a file that it creates exclusively.
Both are native Rust libraries. These dependency APIs were checked against their official documentation.

Excel cannot store NaN or infinity as ordinary numbers.
The writer uses text starting with `__designopt_io_v1__:` for these numbers, typed errors, and typed dates.
Literal text with that prefix is escaped with a `text:` tag.
Default reading decodes these markers. Set `decode_markers = false` to read every external string literally.
NaN payloads and numerical signed zero are not guaranteed to survive XLSX export.
Use run archives for bit-exact numerical storage.

Dates from external files are text representations supplied by calamine.
An Excel date can appear as a serial number rather than an ISO date.
This interface does not convert date systems or interpret date formatting.
Writing a typed date retains its text representation through a marker.

Formula cells expose their saved result. The library does not calculate formulas.
Writing `Text("=1+2")` creates literal text.
The cell-table interface does not retain formatting, formulas, links, macros, merged regions, or charts.
It creates a fresh workbook rather than modifying an existing workbook in place.

Before calamine runs, bounded ZIP expansion scans XML dimensions and explicit or inferred cell coordinates.
The writer does not expand its own output again. It checks sheets, rows, columns, cells, and text before encoding.
After encoding, it checks the ZIP limits from the ZIP directory, as the reader does.
A sheet without written cells counts as one cell, because the encoded sheet dimension is A1.
The reader preflight counts this cell too, so a workbook that the writer accepts passes the same limits on reading.
The scan also limits shared-string allocation hints and rejects XML document types.
These checks prevent sparse coordinates and declared string counts from requesting an excessive allocation.
Borrowed shared-string cells avoid duplicating their text inside the workbook dependency.
Retained output text across all cells must fit `zip.max_total_bytes`, including repeated shared strings.
Default bounds allow 64 sheets, 100000 rows, 4096 columns, and two million dense cells across sheets.
Text allows 128 KiB per cell. Excel's own 32767-character limit also applies to writing.
The ZIP defaults match archive defaults.

### OpenDocument spreadsheets

An OpenDocument spreadsheet is a ZIP archive. Its `content.xml` member holds every sheet.
The attributes `table:number-rows-repeated` and `table:number-columns-repeated` repeat a row or a cell.
A short file can therefore describe a very large grid. calamine also builds every sheet when it opens the file.
So the reader runs a bounded preflight first, on the same bytes that calamine then parses:

1. Archive. The ZIP limits apply, and every entry is expanded within its limits, as for XLSX.
   Bytes that are not a readable ZIP archive give `the .ods workbook is not a readable ZIP archive`.
   The `mimetype` member must hold exactly `application/vnd.oasis.opendocument.spreadsheet`.
   `META-INF/manifest.xml` and `content.xml` must exist. An encrypted package is rejected.
   A parsed XML part must not declare a document type, and it must be well-formed XML 1.0.
   The check covers one root element, the declaration at the start, and every piece of markup:
   characters, names, attributes, references, character data, comments, and processing instructions.
   Names use the character classes of XML 1.0 Appendix B (fourth edition), and prefixes are not resolved,
   as in the XML parser of DesignOptPy. The reader reads every part as UTF-8, so a declared encoding must be UTF-8.
   A part of ASCII bytes only may also declare an ASCII-compatible encoding that Python knows, under any of its Python
   aliases, such as `UTF8`, `US-ASCII`, `ISO-8859-1`, `cp437`, or `macintosh`. The Windows-only codecs `mbcs` and `oem`,
   and `hz`, `unicode_escape`, and `raw_unicode_escape`, which read `~` or `\` as escapes, are rejected.
2. Sheets. Each `table:table` is one sheet, in document order. A sheet needs a unique, nonempty `table:name`.
   A table inside a table, more than `max_sheets` sheets, and a file without a sheet are errors.
3. Positions and extent. Rows and cells advance by their repeat counts, also inside row groups.
   A repeat count is 1 to 4,300 ASCII digits with a value of at least 1.
   A cell with a value, a value type, or a formula is occupied. A styled blank cell is not.
   The extent runs from A1 to the last occupied position.
4. Grid and limits. An occupied position at row 1,048,576 or column 16,384 or later is an error.
   calamine would drop it with a log warning only, so the check comes before every limit.
   Each extent must meet `max_rows` and `max_columns`. The sum of the sheet rectangles must meet `max_cells`.
5. Text. Each cell text must meet `max_text_bytes`. The text of all repeated positions, and each formula text
   once per position, must meet `zip.max_total_bytes` together.

The messages of the format checks are shared with DesignOptPy, which applies the same preflight.
DesignOptPy counts text in characters. This reader counts UTF-8 bytes.
DesignOptPy can also decode a part in another encoding, such as UTF-16, or a part with bytes above 127 that declares
ISO-8859-1. This reader rejects such a part.
After the preflight, calamine parses the bytes. Its sheet names must equal the preflight names.
A parser failure gives `Io("parse ODS workbook: ...")`. White space between the cells of a row is such a failure.

Values: a float, percentage, or currency cell gives `Number`. A Boolean gives `Bool`.
A date or a time gives `DateTime` with its ISO text. Nonempty text gives `Text`, with the marker rule above.
A blank cell, an empty text, and a formula without a saved result give `Empty`.
OpenDocument has no error value type. A program that saves an error result writes text with
`calcext:value-type="error"`. Such a cell gives `Error` with its text, such as `#DIV/0!`.
A number, Boolean, date, or time with this attribute gives the text that DesignOptPy writes with Python `str`,
such as `1.0`, `1e+16`, `True`, `2024-01-02 03:04:05` for `2024-01-02T03:04:05`, or `03:04:05` for `PT03H04M05S`.
A date or time text that python-calamine cannot convert stays as it is, such as `PT36H00M00S`.
Formulas are not recalculated.

Fills: a cell with `table:style-name` follows the `style:parent-style-name` chain of its table-cell styles.
The first style with `fo:background-color` decides. `#` and six hexadecimal digits is the fill.
`transparent` or another value is no fill. A missing name, a cycle, or more than 16 styles give no fill.
Automatic styles of `content.xml` come first, then the styles of the optional `styles.xml`.
Only positions inside the sheet extent get a fill. Column default styles, row styles, and conditional formats
are not resolved, as for XLSX.

## CSV and optional numbers

Use `csv::{CsvOptions, read_csv, write_csv, read_numeric_csv, write_numeric_csv}`.
Literal tables are `Vec<Vec<String>>`. Numerical tables are `Vec<Vec<Option<f64>>>`.
CSV readers do not infer a header. The delimiter defaults to a comma.
Quoted separators, quoted newlines, and escaped quotes follow the CSV library's parser.

An empty numerical field means `None`. `NaN`, `+inf`, and `-inf` are explicit numerical values.
Finite numbers use locale-independent decimal syntax and round-trip decimal output.
Decimal overflow returns an error. Infinity requires an explicit infinity token.
NaN payloads are not retained. Use archives when bit patterns matter.
Numerical tables must be rectangular. Literal tables can allow ragged rows through `CsvOptions`.
Writers reject zero-column records because CSV cannot retain their row count unambiguously.
An empty table remains valid. Use archives for zero-column numerical arrays.
Defaults limit encoded bytes to 16 MiB, records to 100000, fields per row to 4096, and field bytes to 128 KiB.

## Local qualification

Run behavior tests with `cargo test -p designopt-io` from the Rust workspace.
Run static checks separately with `cargo clippy -p designopt-io --all-targets -- -D warnings`.
Tests use small in-memory inputs and temporary directories that remove their own files.
