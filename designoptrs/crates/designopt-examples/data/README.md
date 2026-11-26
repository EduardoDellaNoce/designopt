# Packaged crash study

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

# Batch tutorial workbook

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
