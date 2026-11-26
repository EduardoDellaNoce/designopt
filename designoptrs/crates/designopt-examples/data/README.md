# Packaged data

The lessons and applications of this crate read these files at runtime.

## Crash study workbook

`XRayInputCarCrash.xlsx` is a copy of the DesignOptPy crash workbook:

```text
designoptpy/examples/application_examples/data/XRayInputCarCrash.xlsx
```

Its Other Options sheet uses the option names `number_samples_per_plot`, `monitor`, and `maximum_number_of_plots_per_row`.
The copy makes the native application independent from the DesignOptPy source tree at runtime.
The workbook uses the MIT OR Apache-2.0 license, as the rest of this crate does.

The workbook declares five design variables, one impact speed, three response requirements, and projection/display controls.
The native launcher binds those values to `examples.constant_force_crash`, version `1`.
The evaluator is compiled Rust code in `src/crash_xray.rs`.
Workbook cells provide configuration values. They do not load executable source.

Run from the repository root, with the build environment of the examples README configured:

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin application_crash_workbook
```

The default computes projections without opening a window.
`--samples N` explicitly replaces the workbook projection sample count and prints that change.
`--output NEW_DIRECTORY` exports native CSV, SVG, and portable JSON evidence.
The optional `gui` feature and explicit `--gui` flag enable desktop use.

Forces use newtons, mass uses kilograms, lengths use metres, and speed uses metres per second.
The signed energy balance subtracts absorption capacity from initial kinetic energy.
Peak acceleration uses the larger force divided by mass.
The order signal is the first force minus the second force.
The constant-force model does not resolve a crash time history.

## Model-data workbooks

`model_data_one_sheet.xlsx` and `model_data_two_sheets.xlsx` are the inputs of the lesson
[surrogate_workbook_layouts](../src/bin/surrogate_workbook_layouts.rs).
The lesson reads them with `designopt_io::model_data::read_workbook_model_data`.
They are byte-for-byte copies of the workbooks of the DesignOptPy lesson of the same name.

Both workbooks hold the same five synthetic observations.
A synthetic observation is a generated value, not a measurement of a physical system.
Each observation has three design variables and two measures (responses). The data have no units.
Both files are Excel workbooks in the Office Open XML format (`.xlsx`).
Every cell is a number or header text. The files hold no formulas.

| File | Worksheets | Layout |
| --- | --- | --- |
| `model_data_one_sheet.xlsx` | one sheet, `Tabelle1` | Row 1 is a header row: `DV1`, `DV2`, `DV3`, `QOI1`, `QOI2`. Rows 2 to 6 hold the five observations. The first three columns are design variables. The fourth and fifth columns are measures. |
| `model_data_two_sheets.xlsx` | two sheets, `DVs` and `QoIs` | No header row. The first sheet holds the five design rows (three columns). The second sheet holds the five measure rows (two columns). |

The reader uses the order of the sheets, not their names: the first sheet holds designs, the second sheet holds measures.
The data row index is zero-based and counts the rows after the header row.

| Data row | `DV1` | `DV2` | `DV3` | `QOI1` | `QOI2` |
| --- | --- | --- | --- | --- | --- |
| 0 | 1 | 6 | 11 | 100 | 201 |
| 1 | 2 | 7 | 12 | 101 | 202 |
| 2 | 3 | 8 | 13 | 102 | 203 |
| 3 | 4 | 9 | 14 | 103 | 204 |
| 4 | 5 | 10 | 15 | 104 | 205 |

SHA-256 checksums of the files:

- `model_data_one_sheet.xlsx`: `d9cc48821d5ca09353886bb8352fc4f783dba80a99d401a2177839ca8390787e`
- `model_data_two_sheets.xlsx`: `4c91927010cc7d670a8bf5be38d5a00f5adf09e9e6c76b7ac32368c6588598a2`

The files are small synthetic teaching data. Their document properties name `SSO Toolbox` as the creator.
They hold no personal metadata. They use the MIT OR Apache-2.0 license, as the rest of this crate does.
