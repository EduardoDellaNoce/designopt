# Noisy linear data

These two workbooks are the inputs of [data_to_model_to_solution_space.py](../../data_to_model_to_solution_space.py).
The lesson resolves this folder relative to its own module, so another working directory does not change the input location.
Use its keywords `data_file` and `xray_file` to supply other workbooks.

## Data workbook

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
The least-squares affine fit of all 100 rows gives the coefficients below
(rows: intercept, `x1`, `x2`, `x3`; rounded here).

| Term | `y1` | `y2` |
| --- | --- | --- |
| intercept | 108.902 | 206.601 |
| `x1` | 1.0632 | 3.9135 |
| `x2` | 1.8027 | 5.0639 |
| `x3` | 2.8611 | 5.8127 |

## X-Ray workbook

`XRayInputNoisyLinearData.xlsx` is a five-sheet Box X-Ray workbook that
`designoptpy.sso.xray.parse_xray_workbook` reads.
Its variables and quantities of interest have the names and the order of the data columns.

| Sheet | Content |
| --- | --- |
| `Design Variables` | `x1` in [10, 20], `x2` in [20, 30], `x3` in [30, 40]. Display name, description, and unit are empty. The solution box bounds are empty, so the reader uses the middle half of each range: [12.5, 17.5], [22.5, 27.5], [32.5, 37.5]. |
| `Constant Parameters` | Header row only (no parameter). |
| `Quantities of Interest` | `y1`: lower limit 260, upper limit 275, text `y1 is outside its limits`, purple cell fill `#7030A0`. `y2`: lower limit 550, upper limit 600, text `y2 is outside its limits`, red cell fill `#FF0000`. Display name, description, and unit are empty. |
| `Desired Plots` | The pairs `(x1, x2)`, `(x1, x3)`, and `(x2, x3)`. |
| `Other Options` | `number_samples_per_plot` 1000, `monitor` 2, `maximum_number_of_plots_per_row` 3. |

The reader takes the violation colors from the cell fills.

## Source and license

The workbooks hold technical example data only: observations that follow the affine relation above within the stated noise bounds,
and the problem definition of the lesson.
The data is shipped under the MIT OR Apache-2.0 license.
