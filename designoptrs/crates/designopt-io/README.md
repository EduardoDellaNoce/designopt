# designopt-io

`designopt-io` reads and writes the files of DesignOptRs studies: run archives, workbooks, and comma-separated
values (CSV) tables. It keeps the meaning of every number. A missing value stays missing, and NaN and infinity stay
distinct. Every reader has explicit size limits, and no reader runs formulas, macros, or external programs.
It uses Rust libraries only: it starts no Python, Excel, or browser.

## Install

```shell
cargo add designopt-io
```

## Save a run bit for bit

A run archive is a ZIP file with a JSON manifest and one little-endian `f64` entry per array.
It keeps every floating-point bit pattern, including NaN payloads and signed zero.

```rust
use designopt_io::archive::{ArchiveLimits, NumericArray, RunArchive, decode_archive, encode_archive};

let mut run = RunArchive::default();
run.arrays.insert("history".into(), NumericArray::new(vec![3], vec![1.0, f64::NAN, f64::INFINITY])?);
let bytes = encode_archive(&run, &ArchiveLimits::default())?;
let restored = decode_archive(&bytes, &ArchiveLimits::default())?;
assert!(restored.arrays["history"].values[1].is_nan());
# Ok::<(), designopt_core::DesignOptError>(())
```

## Read a table with missing cells

A blank numerical CSV field is `None`. It never becomes zero or NaN.

```rust
use designopt_io::csv::{CsvOptions, read_numeric_csv};

let table = read_numeric_csv("1.5,,NaN\n2,-inf,3\n".as_bytes(), &CsvOptions::default())?;
assert_eq!(table[0][1], None);
assert!(table[0][2].is_some_and(f64::is_nan));
assert_eq!(table[1][1], Some(f64::NEG_INFINITY));
# Ok::<(), designopt_core::DesignOptError>(())
```

## Formats

| Module | Entry points | Use it for |
| --- | --- | --- |
| `archive` | `write_archive`, `read_archive`, `encode_archive`, `decode_archive` | Exact numerical storage of a run: arrays of any rank and typed metadata. Choose it whenever bits matter. |
| `csv` | `read_numeric_csv`, `write_numeric_csv`, `read_csv`, `write_csv` | Tables that other programs read. Numbers round-trip in decimal, but NaN payloads are not kept. |
| `workbook` | `read_workbook`, `read_workbook_sheet`, `read_cell_fills`, `write_xlsx`, `encode_xlsx` | XLSX and OpenDocument (`.ods`) cell tables with typed cells: number, text, Boolean, error, date, and empty. The file suffix selects the format. The writer writes XLSX only. |
| `model_data` | `read_workbook_model_data` | Paired training data from a workbook: designs and responses, with row diagnostics of the cells that did not convert. |
| `literals` | `parse_spreadsheet_value`, `format_spreadsheet_value` | Configuration cells such as `[1 2; 3 4]` or `{'mass','cost'}`. The grammar reads data only. |
| `outputs` | `staged_output_files` | Write several output files as one batch. A failed batch restores the earlier files. |

Every entry point returns `designopt_core::Result`. An invalid input is `DesignOptError::InvalidInput`, and a file
failure is `DesignOptError::Io`. Each limits type (`ArchiveLimits`, `CsvOptions`, `WorkbookLimits`, `LiteralLimits`,
`OutputLimits`) documents its defaults, and every bound can be changed.

## What is not kept

- Workbooks keep values, not formatting, formulas, links, macros, merged cells, or charts.
  A formula cell gives the result that the program saved.
- XLSX cannot hold NaN or infinity as numbers. The writer stores them as reserved text markers, which the reader decodes.
- The staged output batch is not a crash transaction or a lock. Readers can see intermediate replacements.

The rustdoc of each module states its grammar, limits, and error order.
Build it with `cargo doc -p designopt-io --open`.
