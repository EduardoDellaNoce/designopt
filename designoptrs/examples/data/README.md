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

## Batch tutorial workbook

`batch_tutorial_sphere.xlsx` is a copy of the DesignOptPy tutorial workbook:

```text
designoptpy/examples/tutorials/data/batch_tutorial_sphere.xlsx
```

It is the case table of the lesson `tutorial_07_batch_analysis`, and both files are byte-identical.
It has one sheet, `cases`, with one header row and six case rows.
Each row is one case of a sensitivity study of the SSO options.
Every case searches the radius-five ball around the origin from the same start, and changes one option of the reference case S001.

| `id` | `reference_id` | `number_samples` | `growth_rate` | `consolidation_purity` | `maximum_iterations` | `apply_leanness` |
| --- | --- | --- | --- | --- | --- | --- |
| S001 | (blank) | 200 | 0.2 | 1 | 40 | `"never"` |
| S002 | S001 | 100 | 0.2 | 1 | 40 | `"never"` |
| S003 | S001 | 300 | 0.2 | 1 | 40 | `"never"` |
| S004 | S001 | 200 | 0.1 | 1 | 40 | `"never"` |
| S005 | S001 | 200 | 0.2 | 0.85 | 40 | `"never"` |
| S006 | S001 | 200 | 0.2 | 1 | 20 | `"never"` |

`designopt_sso::batch::read_batch_cases` reads the table. The headers `id` and `reference_id` name the case and its
reference case. The other headers are `BoxSsoOptions` and `ComponentSsoOptions` field names, the DesignOptPy option names.
`prepare_box_batch_cases` or `prepare_component_batch_cases` applies each cell over the fixed options of the lesson.
`number_samples` counts designs per iteration. `growth_rate` and `consolidation_purity` are dimensionless fractions.
`maximum_iterations` is the total iteration count of both stochastic phases (exploration and consolidation together).
The `apply_leanness` cells hold the text `"never"` with the double quotes: a quoted text literal of the batch-table syntax.

The workbook is a six-case sensitivity table of the DesignOpt tutorials. It holds technical settings only.
The headers were converted to the option names above, and the sheet was renamed `cases`; the case values are unchanged.
The workbook uses the MIT OR Apache-2.0 license, as the rest of this crate does.

Run the lesson with this table, from the repository root, with the build environment of the examples README configured:

```powershell
cargo run --manifest-path designoptrs/Cargo.toml -p designopt-examples --bin tutorial_07_batch_analysis --release
```

A saved run copies the table to `Files/batch_tutorial_sphere.xlsx` in its run folder.

## Packaged noisy linear data

`NoisyLinearData.xlsx` and `XRayInputNoisyLinearData.xlsx` are the inputs of the lesson
[data_to_model_to_solution_space](../src/bin/data_to_model_to_solution_space.rs).
They are byte-identical copies of the DesignOptPy workbooks of the same lesson:

```text
designoptpy/examples/surrogate_models/data/noisy_linear_data/NoisyLinearData.xlsx
designoptpy/examples/surrogate_models/data/noisy_linear_data/XRayInputNoisyLinearData.xlsx
```

The lesson resolves this folder relative to the crate manifest, so another working directory does not change the input location.
Its options `--data-file FILE` and `--xray-file FILE` supply other `.xlsx` or `.ods` workbooks.

### Data workbook

`NoisyLinearData.xlsx` has one sheet, `Data`.

- Row 1 holds the column names `x1`, `x2`, `x3`, `y1`, and `y2`.
- Rows 2 to 101 hold 100 data rows. No cell is empty.
- `x1` lies in [10, 20], `x2` in [20, 30], and `x3` in [30, 40]. They are the design variables.
- `y1` and `y2` are the measured quantities of interest (zero-based columns 3 and 4).
- All values are dimensionless double-precision numbers.

The rows follow the affine reference relation

```text
y1_ref = 100 + x1 + 2 x2 + 3 x3
y2_ref = 200 + 4 x1 + 5 x2 + 6 x3
```

plus bounded noise. Every row lies within 4.90 of `y1_ref` and within 9.85 of `y2_ref`
(the deviations range from -4.896 to 4.881 for `y1` and from -9.557 to 9.846 for `y2`).
`data_to_model::reference_relation` returns this relation.
The least-squares affine fit of all 100 rows gives the coefficients below
(rows: intercept, `x1`, `x2`, `x3`; rounded here).

| Term | `y1` | `y2` |
| --- | --- | --- |
| intercept | 108.902 | 206.601 |
| `x1` | 1.0632 | 3.9135 |
| `x2` | 1.8027 | 5.0639 |
| `x3` | 2.8611 | 5.8127 |

### X-Ray workbook

`XRayInputNoisyLinearData.xlsx` is a five-sheet Box X-Ray workbook that `designopt_xray::workbook::read_xray_workbook` reads.
Its variables and quantities of interest have the names and the order of the data columns.
The lesson binds it to the fitted-model evaluator `examples.noisy_linear_surrogate`, version `1`.

| Sheet | Content |
| --- | --- |
| `Design Variables` | `x1` in [10, 20], `x2` in [20, 30], `x3` in [30, 40]. Display name, description, and unit are empty. The solution box bounds are empty, so the reader uses the middle half of each range: [12.5, 17.5], [22.5, 27.5], [32.5, 37.5]. |
| `Constant Parameters` | Header row only (no parameter). |
| `Quantities of Interest` | `y1`: lower limit 260, upper limit 275, text `y1 is outside its limits`, purple cell fill `#7030A0`. `y2`: lower limit 550, upper limit 600, text `y2 is outside its limits`, red cell fill `#FF0000`. Display name, description, and unit are empty. |
| `Desired Plots` | The pairs `(x1, x2)`, `(x1, x3)`, and `(x2, x3)`. |
| `Other Options` | `number_samples_per_plot` 1000, `monitor` 2, `maximum_number_of_plots_per_row` 3. |

The reader takes the violation colors from the cell fills.

### Source and license

The workbooks hold technical example data only: observations that follow the affine relation above within the stated noise bounds,
and the problem definition of the lesson.
The data is shipped under the MIT OR Apache-2.0 license, as the rest of this crate is.
