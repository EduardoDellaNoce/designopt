# Packaged crash study

`XRayInputCarCrash.xlsx` is an unchanged copy of the shipped crash workbook from:

```text
PythonPort/examples/application_examples/data/XRayInputCarCrash.xlsx
```

The copy makes the native application independent from PythonPort at runtime.
`SOURCE-LICENSE.txt` records the license of the copied workbook.

The workbook declares five design variables, one impact speed, three response requirements, and projection/display controls.
The native launcher binds those values to `examples.constant_force_crash`, version `1`.
The evaluator is compiled Rust code in `src/crash_xray.rs`.
Workbook cells provide configuration values. They do not load executable source.

Run from the repository root, with the porting environment configured:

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
