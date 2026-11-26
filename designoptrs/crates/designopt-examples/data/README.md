# Packaged example data

## Packaged crash study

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

## Packaged noisy linear data

`NoisyLinearData.xlsx` and `XRayInputNoisyLinearData.xlsx` are the inputs of the lesson
[data_to_model_to_solution_space](../src/bin/data_to_model_to_solution_space.rs).
They are byte-identical copies of the DesignOptPy workbooks of the same lesson:

```text
designoptpy/examples/simple_examples/data/noisy_linear_data/NoisyLinearData.xlsx
designoptpy/examples/simple_examples/data/noisy_linear_data/XRayInputNoisyLinearData.xlsx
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
