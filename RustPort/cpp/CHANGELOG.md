# Change log

## Unreleased

- Add standard-library C++17 wrappers over the native C ABI, without Python.
- Add owned values, retained objects, strict scalar/array conversions, warnings, and typed failures.
- Add positional/keyword arguments, runtime metadata generation, and named numerical facades.
- Preserve factory-only classes and native defaults without unsupported stubs.
- Add counted callback scopes and scope-bound invocation of native callables.
- Rethrow captured callback exceptions through the standard C++ mechanism, which can copy exception objects.
- Keep copied handle-free error evidence and thread-local `last_error_details()` snapshots.
- Add CMake integration, direct MSVC instructions, separate behavior suites, and two educational examples.
