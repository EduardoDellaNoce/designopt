# Change log

## Unreleased

- The native names, options, and operations of the first parity wave (`designoptrs/crates/designopt-bridge/CHANGELOG.md`) reach C++
  through the runtime operation metadata, including the breaking key renames, the record form of `objective_base_terms`, and
  the state record of convergence callbacks. `LBFGS::minimize_with_constraints` forwards host constraints, residual
  tolerances, and `nonfinite_policy` to `limited_memory_bfgs`; `minimize` does not change.
- Error messages name DesignOptRs instead of DesignOpt, for example `DesignOptRs binding failed with status N`,
  `DesignOptRs C++ wrapper requires C ABI major version 1`, and the compile-time texts
  `unsupported DesignOptRs value conversion` and `Build plain-assert DesignOptRs tests without NDEBUG.`
  Only the message text changes. The exception types and the status codes stay the same.
- **Breaking.** The CMake project is `DesignOptRs`, and applications link the target `DesignOptRs::DesignOptRs`.
  No alias keeps the earlier target name. The header `designopt/designopt.hpp`, the namespace `designopt`, and the C library
  `designopt_c` do not change.
- Follow the agreement with DesignOptPy. The native names and options of `designoptrs/CHANGELOG.md` reach C++ through the runtime operation metadata. The operation `brute_force_sampling` is now `sampling`.
- Follow the native audit remediation: hyphenated names, no model-work evidence, and truss analysis through the generic call.
- Keep C++17 as the public minimum and qualify the same wrapper in C++20 mode.
  Document separate builds with an explicitly required language standard and the same native library.
- Add standard-library C++17 wrappers over the native C ABI, without Python.
- Add owned values, retained objects, strict scalar/array conversions, warnings, and typed failures.
- Add positional/keyword arguments, runtime metadata generation, and named numerical facades.
- Preserve factory-only classes and native defaults without unsupported stubs.
- Add counted callback scopes and scope-bound invocation of native callables.
- Rethrow captured callback exceptions through the standard C++ mechanism, which can copy exception objects.
- Keep copied handle-free error evidence and thread-local `last_error_details()` snapshots.
- Add CMake integration, direct MSVC instructions, separate behavior suites, and two educational examples.
