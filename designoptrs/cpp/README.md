# DesignOptRs C++ interface

This interface calls the native DesignOptRs library through its frozen C ABI.
It requires C++17 or later and the standard library. It needs no Python runtime or external C++ package.
The numerical algorithms remain in Rust. C++ owns input conversion, handle lifetimes, and host callbacks.

Windows release qualification covers C++17 and C++20 with MSVC 14.51.
Both modes use the same headers, generated facades, behavior tests, examples, and native release library.
The checks used the native release library. Qualify changed native libraries and wrapper sources together.

## Language standard policy

C++17 is the public minimum. C++20 consumers use the same wrapper without an adapter or alternate implementation.
`DesignOptRs::DesignOptRs` declares the minimum through CMake's `cxx_std_17` compile feature.
This requirement does not lower a consumer's C++20 setting.
Select C++20 with `-DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_STANDARD_REQUIRED=ON`.
The required setting makes configuration fail when the compiler cannot provide the requested mode.

Keep qualification builds separate for C++17 and C++20. Compile the generator, tests, and examples in each mode.
Run the same behavior suite and both examples against the same native library.
This checks newer language-mode compatibility while retaining the C++17 input and ownership contracts.
The language setting does not change the C application binary interface (ABI) or the numerical algorithms.

## Start here

Read [the fixed API](API.md) for the generic interface.
Run [box_sampling.cpp](examples/box_sampling.cpp) first.
Then read [lbfgs_callbacks.cpp](examples/lbfgs_callbacks.cpp).
Both console examples explain the input domain, native behavior, and limits of the reported evidence.

Include `<designopt/designopt.hpp>` for generic values and calls.
Include generated `<designopt/operations.hpp>` for native function and class names.
Include `<designopt/solvers.hpp>` for the reusable `LBFGS` configuration facade.

```cpp
#include <designopt/operations.hpp>

using namespace designopt;
DesignBox box(std::vector<double>{-1, -2}, std::vector<double>{1, 2});
RealArray points = sample_box(box, 10, kw("seed", 3)).as_real_array();
double volume = box.volume().as_real();
```

The generator reads `dopt_describe()` as a typed `Value` tree.
It generates forwarding functions, class constructors, methods, getters, and native parameter documentation.
It never copies a numerical algorithm or a fixed result-record definition.
Only registered native operations appear. Missing native families do not acquire stubs.
Regenerate the header when the native registry changes.

## Values and results

`Value` owns one native value. A copy clones its tree. A move empties its source.
Object and callback values retain their original shared identity through native reference counts.
`Object` is copyable. Copies retain a reference; moves transfer it.
Destructors never throw.

```cpp
Value options = Value::record();
options.set("max_iterations", 200).set("retain_history", true);

Args args;
args.pos(objective.value()).pos(Value::real_array(initial_point)).pos(Value(bounds));
args.kw("options", options);
Value result = call("limited_memory_bfgs", args);

std::string termination = result["status"].as_text();
bool success = result["success"].as_bool();
std::optional<double> norm = result["projected_gradient_norm"].optional_real();
Value history = result["history"];
```

The snippet assumes an existing `Callback objective`, `std::vector<double> initial_point`, and `Object bounds`.
Named facades accept the same inputs as positional values followed by `kw(name, value)` arguments.
For example, `limited_memory_bfgs(objective, initial_point, bounds, kw("options", options))` forwards the same call.
The native registry checks required inputs, keyword-only inputs, option names, and numerical domains.

`set` inserts a new record key. It rejects duplicate keys and consumes the supplied owned value on failure.
Build option overrides from an empty record. Native defaults remain in effect for omitted keys.
`LBFGS::defaults()` fetches the complete current defaults for inspection.
`LBFGS::minimize_with_constraints` adds a host constraints callback, optional residual tolerances, and the
`nonfinite_policy`; the solver then minimizes the merit of `options["evaluation"]` and qualifies the design with the residuals.
It does not change the solver's options.

`result[key]` and `result[index]` return owned clones.
They remain valid after the parent changes or leaves scope.
`keys()` preserves native record order. Unknown or future result fields remain available.
There is no C++ result struct that can drop new diagnostics.

`Value::none()` and `Value(std::nullopt)` mean native None.
`optional<T>()` maps only None to `std::nullopt`.
A NaN remains a present floating-point value. Empty arrays and numeric zero also remain distinct.
Transport preserves nonfinite values. Individual numerical operations still enforce their native finite-input rules.

Boolean extraction accepts only Boolean values.
Integer extraction rejects real values, including `1.0`, and checks signed and unsigned ranges.
`as<T>()` also checks the target integer or floating-point range.
Real extraction accepts real and integer values. Integer-to-double conversion can round, as in native bridge extraction.
`as_bool()` does not accept numeric zero or one.

## Typed arrays and memory order

`RealArray`, `BoolArray`, and `IndexArray` contain `shape` and `data` vectors.
Data uses row-major order. A matrix with shape `{rows, columns}` stores sample rows consecutively.
Boolean storage uses bytes containing only zero or one. It does not use `std::vector<bool>` bit storage.
Indices use unsigned 64-bit integers.

```cpp
Value matrix = Value::real_array(std::vector<double>{1, 2, 3, 4, 5, 6}, {2, 3});
RealArray copied = matrix.as_real_array();

std::vector<double> column_major{1, 4, 2, 5, 3, 6};
Value same_matrix = Value::real_array(RealView(column_major), {2, 3}, {1, 2});
```

`ArrayView<T>(pointer, length)` borrows contiguous backing storage for one synchronous conversion.
`RealView` is `ArrayView<double>`. It replaces facilities that require C++20.
Stride arguments use signed element units. Omitted strides mean contiguous row-major order.
The native library checks rank, shape products, byte spans, and addressed offsets.
Every addressed offset must stay inside the supplied backing allocation.
The interface does not shift the data pointer to make negative offsets valid.

Rank zero uses shape `{}` and contains one element.
Any zero extent gives an empty array. Rank cannot exceed 32.
The library copies inputs before native work. It does not retain a view or vector's memory.
Array accessors return owned copies, including shape.

## Callbacks and counted probes

`Callback::scalar` adapts `double(RealView)` to a one-vector scalar objective.
Its view borrows the native argument storage without a copy. The view lasts for that invocation only.
General callbacks receive a LIST of positional values and optionally a `Scope`.

```cpp
Callback objective = Callback::scalar([](RealView x) {
    return x[0] * x[0];
});

Callback gradient(Callback::Function([](const Value& args, Scope& scope) {
    Value point = args[std::size_t{0}];
    double observed = scope.request("point.objective", point).as_real();
    (void)observed;
    return Value::real_array(std::vector<double>{2 * point.as_real_array().data[0]});
}));
```

The probe above uses the solver's actual objective and evaluation accounting.
It adds one objective evaluation each time the gradient runs.
Use such a probe only when the callback needs it.
Service names and raw argument shapes belong to each native family.
`Scope::request` does not wrap those arguments in a positional/keywords envelope.
Copied scopes expire together when the callback returns. Later use raises `AbiMisuse`.
Wrong-thread use raises `WrongThread` before native scope access.

The trampoline catches every exception, including non-standard exceptions.
It stores the first original `std::exception_ptr` and returns `DOPT_CALLBACK_FAILED`.
The native failure latch stops later host calls in that operation.
After native code returns that status, the wrapper calls `std::rethrow_exception` with the captured first failure.
A failed counted probe keeps that first exception even if the enclosing callback catches it.
An independent nested native call has its own failure frame.

Original exception preservation requires the outer call and callback trampoline to share the wrapper's `Invocation` frame.
Keep callback construction and native operation entry in the same compiled module: one executable or dynamic-link library (DLL).
Separately compiled Windows DLL copies can have separate `thread_local` frames, even on the same thread.
A callback created in one module can then find no frame for a call started in another module.
The outer call can raise `CallbackFailed` instead of rethrowing the original C++ exception.
Its message contains `what()` text for standard exceptions, or generic text for non-standard exceptions.
This cross-module arrangement has not been runtime-qualified.

Native callbacks received as values also remain intact.
For example, an MMA custom solver receives native objective and constraint callbacks in its four-argument LIST.
MMA means method of moving asymptotes.
Invoke those opaque values through the active scope:

```cpp
// Inside the MMA custom solver callback: args[0] is its native objective callback.
Value arguments = Value::list();
arguments.push(args[std::size_t{1}]); // Initial native subproblem variables.
Value observation = scope.invoke_callback(args[std::size_t{0}], arguments);
```

This sends the raw record `{callback: CALLBACK, arguments: LIST}` to `bridge.callback`.
The native service checks that the callable belongs to this scope.
The wrapper does not turn a native closure into a C++ function pointer or transfer it to another thread.
The callable `Value` may be cloned losslessly, but this invocation path expires with the enclosing scope.

A successful callback transfers a fresh owned `Value` to native code.
Borrowed ABI callback arguments never become an owned callback result directly.
The wrapper clones callback inputs before passing them to user code.
A clone shares the native tree until one of the values mutates, so it copies no array data.
Native callback registration owns user data only after successful registration.
Its final native reference releases that user data exactly once on the owner thread.
The callbacks of a dynamic region also stay on its creating thread.
If native code queries the region on a worker thread, that query fails, and no C++ callback runs there.
Captured user state must remain valid while any native object retains the callback.
Ordinary C++ allocation failure and a destructor that terminates the process remain C++ runtime limits.

## Named SSO, region, and surrogate surfaces

Generated functions include `optimize_box`, region sampling and measure operations, and registered surrogate functions.
SSO means solution-space optimization. Its native callbacks and result records use the same `Value` interface.
No operation requires hand-written JSON.

Factory-only classes have no public constructor from `Args`.
The C++ generator preserves qualified factory names in `designopt::operations`.
`CandidateRegion.fit_box` becomes `designopt::operations::CandidateRegion::fit_box`.
It also becomes `designopt::CandidateRegion::fit_box` when no class member conflicts.
Both return the complete native `Value`.
Wrap an object-valued result explicitly when a named class is useful:

```cpp
DesignBox domain(std::vector<double>{-1, -1}, std::vector<double>{1, 1});
Value evidence = Value::real_array(std::vector<double>{-0.2, -0.1, 0.3, 0.2}, {2, 2});
Value inside = Value::bool_array(std::vector<std::uint8_t>{1, 1});
CandidateRegion region(CandidateRegion::fit_box(domain, evidence, inside).as_object());
Value membership = region.contains(evidence);
```

Qualified names with more than two components use matching nested namespaces under `designopt::operations`.
C++ keywords gain a trailing underscore. Reserved leading underscores use a `native_` prefix.
Generated comments retain the exact native name. Unmapped name collisions cause an explicit generator failure.
Every operation also remains callable through `call("exact.native.name", args)`.

Native surrogate classes also receive named forwarding methods:

```cpp
Surrogate model("linear");
Value samples = Value::real_array(std::vector<double>{0, 1, 2}, {3, 1});
Value measures = Value::real_array(std::vector<double>{1, 3, 5}, {3, 1});
Value fit_evidence = model.fit(samples, measures);
Prediction prediction(model.predict(samples).as_object());
RealArray means = prediction.mean().as_real_array();
Value optional_uncertainty = prediction.standard_deviation();
```

Rows remain observations and columns remain predictors or outputs.
Native options control fit policy and search quality. The wrapper does not replace those defaults.
Unavailable uncertainty remains None. The interface does not invent a zero uncertainty estimate.

## Errors, warnings, and thread ownership

`Error::status()` preserves the C ABI failure status.
Subclasses are `InvalidInput`, `TypeError`, `NumericalError`, `EvaluationError`, `IoError`, `CallbackFailed`,
`Unsupported`, `Busy`, `WrongThread`, `AbiMisuse`, and `Panic`.
Captured host exceptions take precedence when native code returns callback failure, under the same-module condition above.

The C ABI version is 1.0. This wrapper requires the native library that matches its header.

Binding-created exceptions also expose `Error::details()` as a copied `PlainValue` tree.
Absent evidence is pure None. Present evidence is a record with schema `designopt.error-details/1`.
Fields can include `case_id`, `geometry_status`, `region_operation`, and `truss_rejection`.
The wrapper preserves every supplied field and its exact data kind, array shape, None, and nonfinite real representation.
It does not derive missing work, create partial results, or replace unavailable evidence with zero.

`PlainValue` uses only standard-library storage. Its header includes no native ABI header.
It cannot hold an object, callback, C Value, or C error handle.
The wrapper copies native details while those handles remain on their owner thread, then releases the temporary handles.
A copied binding exception can therefore move to another host thread without moving native ownership.

```cpp
PlainValue saved;
try {
    // Run an operation that can fail with structured native evidence.
} catch (const designopt::Error& error) {
    saved = error.details();
}
// saved remains valid after the caught exception and native error handles are gone.
if (!saved.is_none()) {
    std::cout << saved["schema"].as_text() << '\n';
}
```

Pure accessors read exact storage kinds. For example, `PlainValue::as_uint()` requires an unsigned integer.
Wrong-kind pure reads raise `std::bad_variant_access`. Missing record keys or invalid list indices raise `std::out_of_range`.
`Value::to_plain()` also copies ordinary data trees. It rejects object and callback values.

Within the shared `Invocation` frame, the wrapper rethrows captured host failures without wrapping them or adding native handles.
This includes non-standard exceptions.
The C++ runtime can copy an exception during capture or rethrow.
Its dynamic type and payload follow standard runtime and user-defined copy behavior.
The wrapper does not promise a physical exception address or equality with a later `std::current_exception()` capture.
Microsoft documents distinct captures for MSVC. The C++17 draft also permits separate copies.
See [Microsoft exception transport](https://learn.microsoft.com/en-us/cpp/cpp/transporting-exceptions-between-threads?view=msvc-170)
and [C++17 draft N4659, section 21.8.6, paragraph 8](https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2017/n4659.pdf#page=521).
If allocation or exception copying fails, standard runtime substitution rules still apply.
`last_error_details()` exposes a thread-local pure snapshot of the native failure evidence.
This also applies when a user callback originally threw a `designopt::Error`: its original details remain its own.
The outer native annotation is available in the thread-local accessor.

```cpp
try {
    // Run a native operation that invokes a C++ callback.
} catch (...) {
    const std::exception_ptr original = std::current_exception();
    const PlainValue native_evidence = last_error_details();
    // Inspect or retain native_evidence without changing original.
    std::rethrow_exception(original);
}
```

The accessor returns a borrowed `const PlainValue&`. Copy it before further ABI-backed work to keep the data longer.
The next outer `call`, `new_object`, `Object::method`, `describe`, `diagnostics`, or `require_abi` clears that snapshot at entry.
A successful outer operation leaves None. A nested scope request does not clear it at entry.
Failing ABI-backed value accessors also overwrite the snapshot, even outside an outer operation.
For example, `value.as_text()` on a non-text value clears prior evidence to None because that failure supplies no error details.
Successful value accessors leave the snapshot intact. Failures with native details replace it with their copied evidence.
It is not an error history and is not shared with another thread.
Inspecting the copied tree, reading an exception, or releasing native handles does not clear it.
If diagnostic retrieval or copying fails, evidence is unavailable as None. The captured first callback failure still takes precedence.

The default warning handler writes category and message to standard error.
Use `ScopedWarningHandler` to restore the previous handler after a temporary override.
Handlers receive full warning records, including any future fields.
An empty handler explicitly suppresses delivery.

```cpp
ScopedWarningHandler capture([](const Value& warning) {
    std::cerr << warning["category"].as_text() << ": " << warning["message"].as_text() << '\n';
});
// Run calls while capture is alive. Keep this guard on its creating thread.
```

`call_with_warnings`, `new_object_with_warnings`, and `Object::method_with_warnings` return `.result` and `.warnings`.
These calls retain the warning list without invoking a handler.
`diagnostics()` returns native counters without resetting them.

All initial ABI handles belong to their creating thread, including plain values and errors.
A C++ move transfers ownership; it does not change the native owner thread.
Keep live handles and their final release on that thread.
Wrong-thread release intentionally leaks a native reference and increments `diagnostics()["leaked_handles"]`.
The wrapper destructor remains non-throwing. It does not run host release code on the wrong thread.
Copy array or scalar data into ordinary C++ storage before transferring data to another thread.
Concurrent mutation of the same C++ wrapper is not supported.
Native object reentry or concurrent use reports `Busy` rather than blocking.

Binding success means that a native call completed.
Inspect native `status`, `solver_status`, `success`, `feasible`, and `message` fields for algorithm results.
Non-convergence and infeasibility are result signals. They do not automatically become C++ exceptions.
No binding status certifies global optimality.

## Build with CMake

First obtain a qualified native `designopt_c` library and its exact `designopt.h`.
This CMake project does not invoke Cargo, Python, or a package manager.
Use a compiler that supports the selected standard. Release qualification used MSVC 14.51 with `/W4 /permissive- /EHsc`.

From the repository root on Windows:

```powershell
$designoptCmakeRoot = Join-Path $PWD ('.artifacts/' + (Get-Date -Format 'yyyy-MM-dd-HH-mm-ss') + '_cpp-standards-qualification')
foreach ($designoptStandard in @(17, 20)) {
    $designoptCmakeOutput = Join-Path $designoptCmakeRoot "cpp$designoptStandard"
    New-Item -ItemType Directory -Path $designoptCmakeOutput -ErrorAction Stop | Out-Null
    Write-Host "Configure and build C++$designoptStandard."
    cmake -S designoptrs/cpp -B $designoptCmakeOutput `
        "-DCMAKE_CXX_STANDARD=$designoptStandard" "-DCMAKE_CXX_STANDARD_REQUIRED=ON" `
        "-DDESIGNOPT_LIBRARY=$PWD/designoptrs/target/release/designopt_c.dll.lib" `
        "-DDESIGNOPT_RUNTIME_LIBRARY=$PWD/designoptrs/target/release/designopt_c.dll" `
        "-DDESIGNOPT_CPP_BUILD_TESTS=ON" `
        1> "$designoptCmakeOutput/configure.stdout.log" 2> "$designoptCmakeOutput/configure.stderr.log"
    if ($LASTEXITCODE -ne 0) { throw "C++$designoptStandard configuration failed." }
    cmake --build $designoptCmakeOutput --config Release `
        1> "$designoptCmakeOutput/build.stdout.log" 2> "$designoptCmakeOutput/build.stderr.log"
    if ($LASTEXITCODE -ne 0) { throw "C++$designoptStandard compilation failed." }
    Write-Host "Run C++$designoptStandard behavior tests."
    ctest --test-dir $designoptCmakeOutput -C Release --output-on-failure `
        1> "$designoptCmakeOutput/behavior.stdout.log" 2> "$designoptCmakeOutput/behavior.stderr.log"
    if ($LASTEXITCODE -ne 0) { throw "C++$designoptStandard behavior tests failed." }
}
```

Each `-D` argument is one double-quoted string. Windows PowerShell 5.1 passes an unquoted argument that starts with
`-` and contains `=` without expanding its variables, so `-DCMAKE_CXX_STANDARD=$designoptStandard` would reach CMake
as written. The quotes make PowerShell 5.1 and PowerShell 7 expand `$designoptStandard` and `$PWD` first.

Run both educational executables from each build as separate package checks. Retain their output and exit codes.
Keep static, behavior, and package qualification logs separate within the dated artifact folder.
`DESIGNOPT_C_INCLUDE_DIR` can select another directory containing `designopt.h`.
On Unix, set `DESIGNOPT_LIBRARY` to the shared library path.
The runtime library must be discoverable by the operating system's loader.
The optional runtime path copies the Windows DLL beside each executable.
Applications link `DesignOptRs::DesignOptRs` and include generated headers from the build tree.
Cross-compilation needs a generator executable that can run against the host's native library.

## Build directly with MSVC

CMake is optional. The following commands use `cl.exe` directly.
Use PowerShell with the x64 MSVC tool environment already initialized.
Run commands from the repository root.
These commands prepare separate object and executable outputs in a dated artifact folder.

```powershell
$designoptrsCpp = Join-Path $PWD 'designoptrs/cpp'
$designoptNative = Join-Path $PWD 'designoptrs/target/release'
$designoptOutput = Join-Path $PWD ('.artifacts/' + (Get-Date -Format 'yyyy-MM-dd-HH-mm-ss') + '_cpp-qualification')
New-Item -ItemType Directory -Path $designoptOutput | Out-Null
$designoptFlags = @('/nologo', '/std:c++17', '/W4', '/permissive-', '/EHsc', '/utf-8',
    "/I$designoptrsCpp/include", "/I$PWD/designoptrs/crates/designopt-capi/include")

# Package preparation: build the describe-only generator and create the facades.
& cl.exe @designoptFlags "$designoptrsCpp/tools/generate_operations.cpp" `
    "/Fe:$designoptOutput/designopt_generate_operations.exe" "/Fo:$designoptOutput/generate_operations.obj" `
    /link "$designoptNative/designopt_c.dll.lib"
if ($LASTEXITCODE -ne 0) { throw 'C++ generator compilation failed.' }

$designoptPreviousPath = $env:PATH
try {
    $env:PATH = "$designoptNative;$designoptPreviousPath"
    & "$designoptOutput/designopt_generate_operations.exe" "$designoptOutput/include/designopt/operations.hpp"
    if ($LASTEXITCODE -ne 0) { throw 'Native registry facade generation failed.' }
} finally {
    $env:PATH = $designoptPreviousPath
}
```

Keep subsequent checks separate:

1. Static qualification compiles the generator, both examples, and each current test source with the stated flags.
2. Behavior qualification links and runs each discovered `tests/test_*.cpp` executable, with `NDEBUG` undefined.
3. Package qualification links and runs each educational example against the release DLL and generated header.

For each source, add `"/I$designoptOutput/include"` to the flags.
Use `/c` for compilation-only checks.
Use `/UNDEBUG` for behavior tests so plain assertions remain active.
Give every source a separate `/Fo:` output and every linked executable a separate `/Fe:` output.
Link `designopt_c.dll.lib`, and keep the release DLL on `PATH` during execution.
Restore `PATH` with `try/finally`, as shown above.
Discover test and example sources from their folders. Do not maintain a manual source inventory.
Store static, behavior, and package logs separately under the dated artifact folder.
Repeat the direct checks in a new output directory with `/std:c++20` replacing `/std:c++17`.
Keep every other compiler, linker, test, and numerical control unchanged.

## Qualification scope

Source review alone cannot establish ABI linkage, runtime ownership, callback failure preservation, or numerical parity.
Run the checks against the exact library used by applications.

[test_foundation.cpp](tests/test_foundation.cpp) covers typed transport, None versus nonfinite values, scalar ranges,
row-major strides, ownership on error, copied children, moved values and objects, callback failure type and payload, counted scopes,
native Rosenbrock status, and wrong-thread rejection without an intentional leak.
It also covers pure evidence after native release, cross-thread copied exceptions, snapshot clearing and isolation,
the native truss rejection fixture, and captured callback failure payloads with native region annotations.
Separate numerical behavior sources are `test_core.cpp`, `test_point.cpp`, `test_sso_regions.cpp`, and `test_surrogate.cpp`.
CMake discovers existing test sources automatically.

Recheck optional-constructor and dotted-factory generation when the native registry changes.
C ABI checks cover exported symbols, size/stride guards, leak counters, and dependency scope.
Numerical behavior checks cover numerical conversions and callbacks.
Record interface differences, benchmarks, native comparisons, and package checks separately.
This wrapper copies inputs and results for clear ownership. It can add allocation and callback overhead.
No faster numerical policy or cheaper search default is selected here.
