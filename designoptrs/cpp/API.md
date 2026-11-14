# C++ API

This interface requires C++17 or later. All paths are relative to `designoptrs/cpp`.
The same headers and generated facades are qualified in C++17 and C++20 modes on Windows with MSVC 14.51.
Both modes run the same behavior tests and educational examples against the same native library.
See [the README](README.md) for build instructions and qualification scope.

Include `<designopt/designopt.hpp>` for generic calls.
Include generated `<designopt/operations.hpp>` for named functions and classes.
The generator reads the full native `dopt_describe` value tree. It needs no Python.

```cpp
using namespace designopt;
Value options = Value::record();
options.set("retain_history", true);
Args args;
args.pos(Value::real_array(std::vector<double>{1.0, 2.0}));
args.kw("options", options);
Value result = call("operation_name", args);
```

- `Value` owns one native value. Copies clone it. Moves empty the source.
- `Value::none()` and `Value(std::nullopt)` represent native None.
- `Value(bool)`, signed/unsigned integers, floating-point values, and UTF-8 strings construct scalar values.
- `Value::list()`, `push(Value)`, `Value::record()`, and `set(key, Value)` build containers.
- `value[key]` and `value[index]` return owned clones. They never return borrowed handles.
- `keys()`, `size()`, `kind()`, `is_none()`, and `has_handle()` inspect values.
- `as_bool()`, `as_int()`, `as_uint()`, `as_real()`, and `as_text()` read scalars.
- `as<T>()` checks the target scalar range. `optional<T>()` maps None to `std::nullopt`.
- `optional_real()` is shorthand for `optional<double>()`.
- `RealArray`, `BoolArray`, and `IndexArray` have `shape` and `data` vectors.
- `Value::real_array(data, shape)`, `bool_array(data, shape)`, and `index_array(data, shape)` copy arrays.
- A one-argument array constructor uses shape `{data.size()}`.
- Array overloads accept `ArrayView<T>(pointer, length)`, shape, and optional signed element strides.
- `RealView` means `ArrayView<double>`. It supplies `data()`, `size()`, and checked `operator[]`.
- `as_real_array()`, `as_bool_array()`, and `as_index_array()` copy typed arrays, including rank.
- `Args{}.pos(value).kw(name, value)` builds positional and keyword arguments.
- `Args::value()` returns the ABI record containing `positional` and `keywords`.
- `call(name, args)` returns the complete native result as `Value`.
- `new_object(class_name, args)` returns an `Object`.
- `object.method(name, args)` returns the complete method result as `Value`.
- `Object` copies retain the native object. Moves empty the source. `class_name()` returns its native class.
- `Value(object)` and `value.as_object()` retain object references.
- `Callback::Function` is `std::function<Value(const Value&, Scope&)>`.
- `Callback(function)` also accepts `std::function<Value(const Value&)>`.
- Callback input is a LIST of positional arguments. Use `args[0]` for the first argument.
- `Callback::scalar(function)` accepts `double(RealView)` for a one-vector scalar objective. The view borrows native storage for that invocation only.
- `callback.value()` returns a cloned callback value for arguments or records.
- `Scope::request(service, value)` sends the service-specific raw argument value.
- `Scope::invoke_callback(callable_value, positional_list)` invokes an opaque native callback through `bridge.callback` on this active scope.
- A copied `Scope` rejects use after the callback returns. It also rejects wrong-thread calls.
- Callback trampolines catch all exceptions. Calls sharing their wrapper `Invocation` frame rethrow the first captured failure with `std::rethrow_exception` on native callback failure.
- `WarningHandler` is `std::function<void(const Value&)>`, called once per warning record.
- `set_warning_handler(handler)` returns the prior thread-local handler. Empty handlers suppress delivery explicitly.
- `ScopedWarningHandler` restores the previous handler when it leaves scope.
- `call_with_warnings`, `new_object_with_warnings`, and `method_with_warnings` return `.result` and `.warnings` without delivery.
- `describe()` and `diagnostics()` return full native records.
- `Error::status()` returns the ABI status. Subclasses map every non-OK ABI status.
- `Error::details()` returns `const PlainValue&`, copied from native error evidence before native error release.
- `PlainValue` contains only standard-library scalars, text, ordered lists/records, and typed arrays. It retains no native handle.
- `Value::to_plain()` copies a data-only tree and rejects Object and Callback values.
- `PlainValue` offers `is_none`, `kind`, `keys`, `contains`, `size`, `as_list`, `as_record`, scalar/array accessors, and `operator[]`.
- Plain scalar accessors require the exact kind. `PlainValue::get<T>()` exposes an exact storage alternative.
- `last_error_details()` returns `const PlainValue&` for this thread. Copy it before further ABI-backed work.
- Outer `call`, `new_object`, `Object::method`, `describe`, `diagnostics`, and `require_abi` clear that snapshot at entry.
- Successful outer operations leave None. Nested scope requests do not clear the outer snapshot at entry.
- Failing ABI-backed value accessors also overwrite the snapshot. Failures without native error details clear it to None, including `as_text()` on a non-text value.
- Successful value accessors leave the snapshot intact. Pure `PlainValue` reads and native handle release do not clear it.
- Within a shared `Invocation` frame, host callback failures retain their captured type and copy-defined payload, subject to C++ runtime exception-copy semantics. Their native evidence uses `last_error_details()`.
- A fresh `std::current_exception()` capture need not compare equal to the saved pointer. Physical exception-address identity is not promised.
- Copying or destroying a `PlainValue` or binding exception uses no native calls and is safe on another host thread.

Original callback exception preservation requires callback construction and native operation entry in the same compiled module.
A module means one executable or dynamic-link library (DLL).
Separately compiled Windows DLL copies can have separate `thread_local Invocation` frames, even on the same thread.
The outer call can then raise `CallbackFailed` instead of rethrowing the original C++ exception.
The message contains standard-exception `what()` text or generic non-standard-exception text.
This cross-module arrangement has not been runtime-qualified.

Generated free functions and public class constructors accept `const Args&`.
They also accept positional C++ values and `kw("name", value)` arguments.
Positional arguments must precede keywords. The native registry validates parameter names and kinds.
Generated object methods and getters return generic `Value` objects.
Factory-only classes have no `Args` constructor. They can wrap an existing `Object` of the exact native class.
Qualified factories have matching namespaces under `designopt::operations` and static class facades when names do not conflict.
`LBFGS` is an optional reusable solver configuration in `<designopt/solvers.hpp>`.

The C++ owner writes `tests/test_foundation.cpp` only.
Family owners reserve these separate files:

| Owner | Test file |
| --- | --- |
| E1 | `tests/test_core.cpp` |
| E2 | `tests/test_point.cpp` |
| E3 | `tests/test_sso_regions.cpp` |
| E4 | `tests/test_surrogate.cpp` |

All handles initially belong to their creating thread. Destructors never throw.
Wrong-thread release uses native leak diagnostics. It does not call host destructors on the wrong thread.
Pure `PlainValue` copies and copied binding exceptions contain no such handles.
The native header revision 2 adds `dopt_error_details` as its 45th export. ABI version 1.0 remains unchanged.
