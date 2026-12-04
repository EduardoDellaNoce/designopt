# designopt-python

`designopt-python` is the Rust source of the `designoptrs` Python package. It exposes the native DesignOptRs
methods to NumPy through PyO3. It holds no numerical method of its own, so a Python call runs the same native code
as a Rust call. The crate is not published on crates.io: Python users install the wheel.

## Install

```shell
python -m pip install designoptrs
```

To build the extension from this crate, follow [Build the Python package](../../CONTRIBUTING.md#build-the-python-package).
The bindings compile only with the `python` feature. Without it, the crate has no PyO3, NumPy, or Python dependency,
so the Rust workspace builds and tests without an interpreter.

## Where the contracts live

| Contract | Home |
| --- | --- |
| How to use the package, with examples | The [Python package guide](../../python/README.md) |
| Each function, its inputs, and its result records | The binding doc comments, shown by Python `help()`, and the type stubs `python/designoptrs/_native.pyi` |
| Copied inputs, the interpreter lock, callback exceptions, and thread ownership | The crate documentation in `src/lib.rs` |
| Package metadata and the selected Cargo feature | [`designoptrs/pyproject.toml`](../../pyproject.toml) |
