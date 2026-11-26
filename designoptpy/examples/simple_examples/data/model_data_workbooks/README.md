# Model-data workbooks

These two workbooks are the inputs of [surrogate_workbook_layouts.py](../../surrogate_workbook_layouts.py).
The lesson reads them with `designoptpy.core.io.read_workbook_model_data`.
The lesson resolves this folder relative to its own module, so keep the folder when you copy the lesson.

Both workbooks hold the same five synthetic observations.
A synthetic observation is a generated value, not a measurement of a physical system.
Each observation has three design variables and two measures (responses).
The data have no units.

## File format

Both files are Excel workbooks in the Office Open XML format (`.xlsx`).
Every cell is a number or header text. The files hold no formulas.

| File | Worksheets | Layout |
| --- | --- | --- |
| `model_data_one_sheet.xlsx` | one sheet, `Tabelle1` | Row 1 is a header row: `DV1`, `DV2`, `DV3`, `QOI1`, `QOI2`. Rows 2 to 6 hold the five observations. The first three columns are design variables. The fourth and fifth columns are measures. |
| `model_data_two_sheets.xlsx` | two sheets, `DVs` and `QoIs` | No header row. The first sheet holds the five design rows (three columns). The second sheet holds the five measure rows (two columns). |

The reader uses the order of the sheets, not their names: the first sheet holds designs, the second sheet holds measures.

Cell values. The data row index is zero-based and counts the rows after the header row.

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

## Source and license

The files are small synthetic teaching data. They contain only numbers and header text.
Their document properties name `SSO Toolbox` as the creator. They hold no personal metadata.
The data is licensed under the MIT OR Apache-2.0 license, as the rest of the examples are.
