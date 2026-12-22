# designopt-capi

`designopt-capi` is the C interface of DesignOptRs. It lets any language with a C foreign-function interface call
the native methods, and the C++ and Julia interfaces are built on it. It adapts the safe
[`designopt-bridge`](../designopt-bridge/README.md) crate to C99. It holds no numerical method and has no Python
dependency. Every C call keeps the native result signals: a completed call is not a converged optimization.

## Build

From `designoptrs`:

```shell
cargo build -p designopt-capi --release
```

The library is named `designopt_c`. The build gives a dynamic library, a static library, and a Rust library.
The library embeds the Joe–Kuo Sobol direction numbers.
Include the [Joe–Kuo license](../designopt-core/src/_sobol/LICENSE.txt) when distributing the library or an executable that links it statically.
The release profile must keep `panic = "unwind"`, because every export catches Rust panics.
The [C++ guide](../../cpp/README.md) and the [Julia guide](../../julia/DesignOptRsWrapper/README.md) build on this
library. [CONTRIBUTING.md](../../CONTRIBUTING.md#test-the-c-interface) has the qualification commands.

## See the available operations

`designopt-describe` prints every registered operation and class as JSON. It never runs an operation.

```shell
cargo run -p designopt-capi --bin designopt-describe
```

The same description is available at run time through `dopt_describe`.

## The contract

The header [`include/designopt.h`](include/designopt.h) is the public contract. Its opening comment defines the
result signals, the value kinds, array strides, ownership and consumption, owner threads, the callback protocol,
and panic isolation. The comments of `dopt_error_details` and `dopt_diagnostics` define the typed error evidence and
the diagnostic counters.

The crate documentation of `src/ffi` explains how the implementation keeps these rules.
Build it with `cargo doc -p designopt-capi --document-private-items --open`.
