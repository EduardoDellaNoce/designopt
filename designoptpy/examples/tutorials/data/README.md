# Tutorial data

This folder holds the input data of the tutorials.
A tutorial resolves its data file relative to its own module, so the folder must stay beside the lessons.

## Batch tutorial workbook

[batch_tutorial_sphere.xlsx](batch_tutorial_sphere.xlsx) is the case table of [tutorial 07](../tutorial_07_batch_analysis.py).
It has one sheet, `cases`, with one header row and six case rows.
Each row is one case of a sensitivity study of the box SSO options.
Every case searches the radius-five ball around the origin from the same start, and changes one option of the reference case S001.

| `id` | `reference_id` | `number_samples` | `growth_rate` | `consolidation_purity` | `maximum_iterations` | `apply_leanness` |
| --- | --- | --- | --- | --- | --- | --- |
| S001 | (blank) | 200 | 0.2 | 1 | 40 | `"never"` |
| S002 | S001 | 100 | 0.2 | 1 | 40 | `"never"` |
| S003 | S001 | 300 | 0.2 | 1 | 40 | `"never"` |
| S004 | S001 | 200 | 0.1 | 1 | 40 | `"never"` |
| S005 | S001 | 200 | 0.2 | 0.85 | 40 | `"never"` |
| S006 | S001 | 200 | 0.2 | 1 | 20 | `"never"` |

- `designoptpy.sso.read_batch_cases` reads the table. The headers `id` and `reference_id` name the case and its reference case.
  The other headers are `BoxSsoOptions` field names, and each cell holds the option value of its case.
  The same names are `ComponentSsoOptions` fields, so the table also serves the component searches of the lesson.
- Units: `number_samples` counts designs per iteration. `growth_rate` and `consolidation_purity` are dimensionless fractions.
  `maximum_iterations` is the total iteration count of both stochastic phases (exploration and consolidation together).
- The `apply_leanness` cells hold the text `"never"` with the double quotes: a quoted text literal of the batch-table syntax.
- The reader returns whole-number cells as integers, also the `consolidation_purity` 1 of S001.

Run the lesson with this table:

```shell
uv run python examples/tutorials/tutorial_07_batch_analysis.py
```

### Source and license

The workbook is a six-case sensitivity table of the DesignOpt tutorials. It holds technical settings only.
The headers were converted to the option names above, and the sheet was renamed `cases`; the case values are unchanged.
The data is licensed under the MIT OR Apache-2.0 license.
