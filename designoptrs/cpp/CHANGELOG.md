# Change log

## Unreleased

### One matching rule for choice names

- Choice names in bridge calls follow the choice-name rule of `designopt_core::choice_names`: a user-supplied name
  matches a valid name when both are equal after the ASCII letters `A` to `Z` are lowered and `_` is read as `-`;
  nothing else changes. The rule reaches C++ through the bridge; no C++ code changes. Result signal: none. Every
  name that was accepted before selects the same choice and gives the same result; the rule only accepts more
  spellings.
- The rule also covers the Gaussian-process `optimize_hyperparameters` selectors and the population enumerations of the
  bridge, and every bridge error for an unknown choice name lists the canonical names (`<option> must be one of '<a>',
  '<b>'; got '<given>'`). The former texts such as `unknown solver: <name>` change for C++. Result signal: none.

- The native names and options of the third and fourth parity waves (`designoptrs/crates/designopt-bridge/CHANGELOG.md`)
  reach C++ through the runtime operation metadata: the `face_point_preference` keyword of
  `find_convex_hull_facet_normal_inside`, the hard linear rows of the common-design options and of the prepared family
  assignments, `proposal_rounds` and the per-start `trials` of the surrogate results, the new operation
  `select_boundary_band`, and the Bayesian study options, statuses, and records with the factory-only
  `FeasibilityModel` class. No C++ source changes.
- The native names, options, and operations of the first parity wave (`designoptrs/crates/designopt-bridge/CHANGELOG.md`) reach C++
  through the runtime operation metadata, including the breaking key renames, the record form of `objective_base_terms`, and
  the state record of convergence callbacks. `LBFGS::minimize_with_constraints` forwards host constraints, residual
  tolerances, and `nonfinite_policy` to `limited_memory_bfgs`; `minimize` does not change.
- The host protocols that complete the first parity wave reach C++ through the runtime operation metadata and the
  existing scope services (`Scope::request`): the `solve` workflow with every native solver, the three mapped
  workflows, `bayesian_optimization` with the `BayesianSurrogate` class and the `point.surrogate_prediction` service,
  the evaluator form of the line searches, the family `metaheuristic` with the `sso_regions.assignment_cost` service,
  host base samplers of the component feasible samplers, and plain evaluator metadata. No C++ source changes.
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
