# DesignOptRs C++ interface

This interface calls the native DesignOptRs library from C++17 or later, through its C interface.
Use it to run the DesignOptRs optimizers, solution space methods, and surrogate models inside a C++ program.
It needs only the standard library: no Python runtime and no other C++ package.
The numerical algorithms stay in Rust. C++ owns the conversion of values, the handle lifetimes, and your callbacks.

## Build

1. Build the C library from `designoptrs`: `cargo build --release -p designopt-capi`.
   This writes `designopt_c.dll` and `designopt_c.dll.lib` on Windows, and `libdesignopt_c.so` or `libdesignopt_c.dylib` on Unix,
   to `designoptrs/target/release`.
2. Configure and build this folder with CMake. From the repository root on Windows:

```powershell
cmake -S designoptrs/cpp -B build/designopt-cpp `
    "-DDESIGNOPT_LIBRARY=$PWD/designoptrs/target/release/designopt_c.dll.lib" `
    "-DDESIGNOPT_RUNTIME_LIBRARY=$PWD/designoptrs/target/release/designopt_c.dll"
cmake --build build/designopt-cpp --config Release
```

On Unix, set `DESIGNOPT_LIBRARY` to the shared library and omit `DESIGNOPT_RUNTIME_LIBRARY`.
The operating system loader must find the shared library at run time.
Quote each `-D` argument in PowerShell: Windows PowerShell 5.1 does not expand `$PWD` in an unquoted argument that starts with `-`.
[CMakeLists.txt](CMakeLists.txt) documents the other cache options.

The build first runs a generator against the library. The generator reads the operation registry of the library
and writes `designopt/operations.hpp`: one forwarding function or class for each native operation.
Regenerate it when you change the native library.

In your own CMake project, add this folder with `add_subdirectory` and link `DesignOptRs::DesignOptRs`.
It requires C++17. Set `-DCMAKE_CXX_STANDARD=20` to use C++20 with the same headers.
CMake is optional: compile [tools/generate_operations.cpp](tools/generate_operations.cpp), run it with the output path
of `operations.hpp`, then compile your program with `include/`, the generated folder, and
`../crates/designopt-capi/include` on the include path, and link `designopt_c`.

## Minimize a function

```cpp
#include <designopt/operations.hpp>
#include <designopt/solvers.hpp>
#include <iostream>

int main() {
    using namespace designopt;
    require_abi();  // check that the loaded library matches this header
    PointBounds bounds(std::vector<double>{-3, -3}, std::vector<double>{3, 3});
    const auto rosenbrock = Callback::scalar([](RealView x) {  // minimum at (1, 1)
        const double valley = x[1] - x[0] * x[0];
        return 100 * valley * valley + (1 - x[0]) * (1 - x[0]);
    });
    Value options = Value::record();
    options.set("max_iterations", 400);  // omitted options keep the native defaults
    const Value result = LBFGS(options).minimize(rosenbrock, {-1.2, 1}, bounds);

    const RealArray point = result["point"].as_real_array();
    std::cout << result["status"].as_text() << ", success " << std::boolalpha << result["success"].as_bool()
              << ": " << point.data[0] << ", " << point.data[1] << '\n';
}
```

A successful call does not mean a successful optimization.
The call returns normally when the solver stops at its iteration limit or ends infeasible.
Check `status`, `success`, and `feasible` in the result before you use the design.
A C++ exception means that the call itself failed, for example with invalid input.

## What you can call

| Entry point | Header | Use it for |
| --- | --- | --- |
| Generated functions and classes, such as `sample_box`, `optimize_box`, `DesignBox`, `Surrogate` | `operations.hpp` | Typed calls. Named arguments use `kw("seed", 3)`. |
| `call("exact.native.name", args)`, `new_object`, `Object::method` | `designopt.hpp` | Every native operation, also one that the generator could not name. |
| `LBFGS` | `solvers.hpp` | Repeated limited-memory BFGS solves with one set of options. |
| `describe()`, `diagnostics()` | `designopt.hpp` | The registry with signatures, defaults, and documentation, and the native counters: leaked and live handles, caught panics, and callback failures. |

Generated comments keep the exact native name and its documentation.
Read the documentation of an operation before you choose its options: each operation owns its input domains and defaults.

## Rules for values, threads, and callbacks

- **Results are complete records.** `Value` holds any native value. `result[key]` returns an owned copy, and
  `keys()` lists every field, so no new diagnostic is lost.
- **Copies, not views.** Inputs are copied before native work, and array accessors return copies.
  A `RealView` in a callback borrows the argument only until the callback returns.
- **Row-major arrays.** `RealArray`, `BoolArray`, and `IndexArray` hold `shape` and row-major `data`: one sample per row.
  `Value::real_array(view, shape, strides)` reads other layouts.
- **None is not NaN.** `optional_real()` and `optional<T>()` map only native None to `std::nullopt`. A NaN stays a value.
- **Strict extraction.** `as_bool()` accepts only Booleans, and integer extraction rejects reals such as `1.0`.
- **One owner thread.** Every `Value`, `Object`, and `Callback` belongs to the thread that created it.
  Use and destroy it there. Use on another thread raises `WrongThread`. Release on another thread leaks the native
  reference and counts it in `diagnostics()["leaked_handles"]`. To move data to another thread,
  copy it into ordinary C++ storage first, for example with `as_real_array()` or `to_plain()`.
- **No concurrent use of one object.** Reentry into a native object that is still busy raises `Busy`. It does not wait.
- **Callback exceptions come back unchanged.** A callback exception stops the operation, and the call rethrows the
  first original exception. This needs the callback and the call in the same executable or DLL; see `Callback` in
  [designopt.hpp](include/designopt/designopt.hpp).
- **Errors carry evidence.** Each `designopt::Error` has a `status()` and `details()`, a copied `PlainValue` that
  stays valid on any thread. `last_error_details()` gives the evidence of the last failed call on this thread.
- **Warnings** go to standard error by default. `ScopedWarningHandler` replaces the handler for one scope, and the
  `*_with_warnings` calls return the warnings with the result.

## Learn more

- [box_sampling.cpp](examples/box_sampling.cpp): boxes, fixed coordinates, and copied arrays. Run it first.
- [lbfgs_callbacks.cpp](examples/lbfgs_callbacks.cpp): gradients, counted probes, progress callbacks, and the full result record.
- [designopt.hpp](include/designopt/designopt.hpp): the reference for every type and call.
- [CONTRIBUTING.md](../CONTRIBUTING.md#test-the-c-interface): the test procedure in C++17 and C++20.
