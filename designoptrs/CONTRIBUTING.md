# Contributing

This guide explains how DesignOptRs relates to DesignOptPy, the Python implementation in this repository.
It also gives the checklist that moves a confirmed DesignOptPy behavior into DesignOptRs.

Other documents hold the rest of the development contract. This guide does not repeat them:

- [PORTING.md](PORTING.md) gives the native development contract and the local toolchain.
- [qualification.md](qualification.md) describes the check groups of `xtask`, the local quality assurance runner.
- The README and the CHANGELOG of each crate describe its methods and its changes.
  The [component table](README.md#choose-a-component) links each crate README.

Paths of DesignOptRs files in this guide start at the `designoptrs` folder.
Paths of DesignOptPy files and of `AGENTS.md` start at the repository root.

A reference from DesignOptRs to DesignOptPy is plain text, never a Markdown link.
It names the file path from the repository root in code format and the section heading in quotation marks,
for example `designoptpy/CONTRIBUTING.md`, section "Documentation".
DesignOptPy follows the same rule for its references to DesignOptRs.
Each implementation is complete in its own folder, and some checks work on a copy of one folder.
For example, the DesignOptPy release checks copy only the `designoptpy` folder and reject a link whose target is missing.
A Markdown link across the two folders does not resolve in such a copy.

## DesignOptPy is the reference

DesignOptPy is the reference for learning, research, and experimentation.
DesignOptRs is the stable, fast implementation and a full product of its own.

DesignOptRs holds no numerical capability, option, result field, or result signal that DesignOptPy lacks.
A result signal is a result value that tells the caller what happened, for example a status, a flag, or a stop reason.
To add such an item, add it to DesignOptPy first. Then promote it with the checklist in
[Promote a DesignOptPy behavior](#promote-a-designoptpy-behavior).

The rule does not cover these kinds of work:

- Performance work that keeps the results. State any tradeoff in solution quality,
  as `AGENTS.md`, section "General Best Practices", requires.
- The interfaces to other languages: Python, C++, and Julia.
- The lessons of `designopt-examples`.

This guide uses these terms:

- A **promotion** moves one confirmed DesignOptPy behavior into DesignOptRs.
- A **counterpart** is a public item of a DesignOptRs library component that has the same behavior under the shared names.
  The library components are the crates of the [component table](README.md#choose-a-component) without the interface rows:
  core, point optimization, solution spaces, regions, surrogates, trusses, engineering applications, input/output,
  plotting, and X-Ray.
  The interfaces (Python, C++, Julia, and the operation bridge) and `designopt-examples` are not library components.
  Code that exists only in `designopt-examples` is lesson code, not a counterpart.
- A **marker** is the DesignOptPy documentation text that labels an item **Not yet in DesignOptRs** or **Python only**.
  DesignOptPy marks a public item Not yet in DesignOptRs when DesignOptRs has no counterpart or an incomplete one.
  It marks a SciPy, scikit-learn, or SymPy adapter Python only when DesignOptRs fills the role of the adapter with a native algorithm.
  Such an adapter gets no counterpart, and its marker names the native algorithm.
  A **stable** item carries no marker. `designoptpy/README.md`, section "Stability labels", defines the three labels
  and what each label promises to a caller.
  DesignOptRs documentation carries no stability label.

Theory: one implementation is the reference, so each contract has one place where it is designed, tested, and settled.
Research changes contracts often: it adds options and result fields, and it corrects result signals.
DesignOptPy carries that cost alone while a behavior is not yet in DesignOptRs.
A promotion then copies a settled contract and its expected outputs into DesignOptRs.
An item that exists only in DesignOptRs has no reference, so no test can show that the two implementations agree on it.

## Promote a DesignOptPy behavior

A promotion ports one confirmed DesignOptPy behavior to the library crate that owns its domain.
It keeps the DesignOptPy contract and records the DesignOptPy outputs as reference vectors.
It is complete when the DesignOptPy item loses its Not yet in DesignOptRs marker.

### A confirmed behavior

A DesignOptPy behavior is confirmed when all of these conditions hold:

- **Merged:** it was reviewed and merged.
- **Documented:** its docstrings and its component README state the contract: purpose, inputs and outputs,
  numerical domain, errors, and result signals (`designoptpy/CONTRIBUTING.md`, section "Documentation").
- **Tested:** its behavior tests pass in the full local run of DesignOptPy,
  `uv run python run_local_quality_checks.py` and `uv run python run_all_tests.py --fail-on-skips`
  (`designoptpy/CONTRIBUTING.md`, section "Prepare and run focused tests").
- **Settled:** no known open defect, open contract question, or planned interface change concerns it.
- **Named:** its shared names are final (see [Shared names](#shared-names)).
- **Selected:** a maintainer decided to promote it.
  A maintainer is a person who decides the scope and the releases of the repository,
  with the meaning of `designoptpy/CONTRIBUTING.md`, section "Versions and releases".
  Benchmark and research studies stay in DesignOptPy unless a maintainer decides otherwise.

A behavior that fails one condition stays in DesignOptPy with its Not yet in DesignOptRs marker.

Theory: the reference vectors record DesignOptPy outputs.
A port of a wrong or unsettled behavior copies the defect into DesignOptRs.
The next DesignOptPy fix then makes the two implementations disagree, and the fix must reach DesignOptRs and every interface.
A rename after the promotion also touches both implementations and every interface.
The conditions move these costs before the port, where only DesignOptPy changes.

### Steps

1. Check that the behavior is confirmed (see [A confirmed behavior](#a-confirmed-behavior)).
   Start from a commit that contains it. This commit is the promotion base.
2. Take the shared names from DesignOptPy (see [Shared names](#shared-names)).
3. Write the reference vectors from DesignOptPy at the promotion base (see [Reference vectors](#reference-vectors)).
4. Implement the behavior in the owning library crate. Follow [PORTING.md](PORTING.md).
   Keep the DesignOptPy contract: options, defaults, validation, outputs, result signals, unavailable values, and edge cases.
   Use native algorithms. Do not call Python.
5. Test the behavior. One test reads each vector file and compares with the tolerance that the file states.
   Add behavior tests for the validation errors.
   Test random behavior through invariants with a fixed seed, because native ChaCha8 seeds do not reproduce NumPy draws
   (see [Native conventions](README.md#native-conventions)).
   Name each test after the behavior that it protects, and state the regression in its documentation.
6. If the port shows a DesignOptPy defect or an unclear contract, stop the port.
   Fix or settle DesignOptPy first, write the affected vector files again, and then continue.
   Do not port a known defect. Do not fix it only in DesignOptRs.
7. Document the behavior and record it in the changelogs (see [Documentation and changelogs](#documentation-and-changelogs)).
8. Expose the behavior in the interfaces (see [Interface exposure](#interface-exposure)).
9. In the same change as steps 4 and 5, remove the Not yet in DesignOptRs marker of the DesignOptPy item.
   `designoptpy/CONTRIBUTING.md`, section "Stability labels and promotion", describes how.
10. Run the checks:
    - The DesignOptPy static checks for the changed docstrings: `uv run python run_local_quality_checks.py` from `designoptpy`.
    - For each changed crate, `cargo test -p <crate>` from `designoptrs`.
    - For each changed crate, `& $qa test --package <crate>` and `& $qa static --package <crate>`, each with a new
      `--artifacts` folder. `$qa` is the copied `xtask` launcher of
      [Prepare the installed compiler](qualification.md#prepare-the-installed-compiler).
    - The lane of each changed interface (see [qualification.md](qualification.md)).
    - `python designoptrs/python/qualification/check_sources.py --output <new folder>/check-sources.json`
      from the repository root, when `designoptrs/python` changes.

Theory: step 9 keeps the label truthful.
The Not yet in DesignOptRs marker states a fact about DesignOptRs: no complete counterpart exists.
The change that merges the counterpart changes that fact, so the same change removes the marker.
Step 6 keeps one reference. A fix only in DesignOptRs would make DesignOptRs the reference for that behavior.

### Reference vectors

A reference vector file is a small JSON file with deterministic inputs and the expected outputs of one DesignOptPy behavior.
Native tests read it, so DesignOptRs keeps the DesignOptPy behavior without a Python runtime.

Production:

- A short script calls the public DesignOptPy functions at the promotion base and writes the file.
- Run the script outside the repository tree or in a new folder of the ignored `.artifacts` folder. Do not commit it.
  The vector file is the record of the behavior.
  A committed script would make the DesignOptRs tree depend on the DesignOptPy sources.

Format:

- One JSON object with the keys `description` and `cases`.
- The description names the DesignOptPy functions, states the behavior (with its formula when it is short),
  and states the tolerance.
  It names the Python version when the output depends on it, for example "Generated with Python 3.14.6"
  in the number-format vectors of `designopt-core`.
- Each case holds named inputs and expected outputs with the DesignOptPy argument and field names.
- Keep a few cases with small arrays. Include the edge cases and the error cases of the contract.
  Encode an error as the existing files of the crate do.

This example shortens the growth-rate vectors of `designopt-sso` to one case:

```json
{
  "description": "Growth multipliers of the volume and volume-conservative policies. ... Compare with relative tolerance 1e-12.",
  "cases": [
    {
      "policy": "volume",
      "purity": 0.8,
      "target": 0.7,
      "dimension": 2,
      "fraction": 0.6,
      "minimum_growth_exponent": 1.0,
      "factor": 1.4696106481790514
    }
  ]
}
```

JSON encoding:

- Write strict JSON with `json.dumps(..., allow_nan=False)`.
  Strict JSON has no literal for NaN or infinity. The default `json.dumps` writes `NaN` and `Infinity`,
  which strict readers such as `serde_json` reject. With `allow_nan=False`, such a value raises `ValueError`,
  so the script must encode it with a tag.
- Keep floats at Python `repr` precision, the default of `json`.
  `repr` writes the shortest text that reads back to the same double-precision value.
- Encode a non-finite value as `{"state": "nonfinite", "value": "nan"}`, with `"positive_infinity"` or
  `"negative_infinity"` in place of `"nan"` for the infinities.
- Encode `None` as `{"state": "unavailable"}`.
  An unavailable value differs from NaN. DesignOptRs reports it as `None` (see [Native conventions](README.md#native-conventions)).

Location and name:

- Put the file at `crates/<owning crate>/tests/data/reference-vectors/<behavior-name>.json`.
  The behavior name is kebab-case and unique in the folder.
- Existing files keep their names, including the short label in front of the behavior name.
  A rename would change tests and source notes without a change of behavior.

Source note:

- The source note of a crate records the provenance of its test data: where the data comes from and under which license.
- Add one entry to the note for each new file: the file name, the DesignOptPy functions that produced it,
  where the tolerance is stated, and the test that reads it. Keep the license paragraph of the note.
- Most crates keep the note at `tests/data/SOURCE-LICENSE.txt`.
  `designopt-regions` keeps it at `tests/data/reference-vectors/SOURCE-LICENSE.txt`.
  In a crate without a note, create one with the same license paragraph.

Rust check:

- A local helper of the test file reads the vector file from `CARGO_MANIFEST_DIR`,
  for example `reference_vector` in `crates/designopt-sso/tests/default_start_boxes.rs`.
- Other local helpers decode the tags,
  for example `number` and `optional` in `crates/designopt-regions/tests/point_hull_functions.rs`.
- The documentation of each test states the tolerance.
- For exact float comparisons, enable the `float_roundtrip` feature of the `serde_json` development dependency,
  as `crates/designopt-regions/Cargo.toml` does.
  The default float parser of `serde_json` is fast but not always correctly rounded,
  so a rare value can read back one unit in the last place away from its text. The feature makes each parse exact.

Tolerance:

- Compare counts, indices, Booleans, text, and order exactly.
- For floats, use the tightest tolerance that the arithmetic supports,
  for example a relative `1e-12` when both implementations evaluate the same formula.
- A looser tolerance needs its reason in the description,
  for example an equivalent algorithm with a different factorization.

Theory: each floating-point operation rounds its result by at most half a unit in the last place.
For a normal finite double-precision result, that is a relative error of at most about `1.1e-16`.
When both implementations evaluate the same formula in the same operation order, their results can still differ
in the last places, because the math libraries can round elementary functions such as `exp` differently.
A relative `1e-12` leaves a wide margin for that difference and still detects a changed formula.
The bound does not hold in three cases, so the tolerance must then follow from the numerical domain of the behavior:

- Cancellation: in a sum of two values of opposite sign, or a difference of two values of the same sign,
  with nearly equal magnitudes, the leading digits cancel.
  The earlier rounding errors of the operands then form a large part of the result,
  so the result loses relative accuracy, and another operation order can change it completely.
  For example, `(1e16 + -1e16) + 1.0` gives `1.0`, but `1e16 + (-1e16 + 1.0)` gives `0.0`.
  Compare such results with an absolute tolerance scaled to the magnitude of the terms, or keep the operation order.
- Accumulation: a long sum or iteration adds one rounding error per step,
  and the condition of the problem can enlarge the total.
- Underflow: a result below the normal range keeps fewer significant bits, down to zero,
  so its relative error can reach 1. Compare such values with an absolute tolerance.

A different factorization rounds at other steps, so it needs the same reasoning.

Random behavior has no reference vector. Native ChaCha8 seeds do not reproduce NumPy draws,
so no fixed output can agree. Test its invariants instead, for example bounds, counts, and result signals.

DesignOptPy tests keep their own expected values.
A DesignOptPy test whose fixture is the same case as a vector file names that file in its docstring.
No DesignOptPy test reads the vector files, because the DesignOptPy source archives and its release checks
contain only files of the `designoptpy` folder.
A DesignOptPy change that departs from a vector therefore fails only when a DesignOptPy test covers the same case.
Follow [Change a promoted behavior](#change-a-promoted-behavior) for each change of a stable item.

### Shared names

- The DesignOptPy names are the reference: option names, option values, result field names,
  status and stop-reason values, and the keys and headers of shared file formats.
- Option values and native result names have one spelling. Option values are usually hyphenated.
  Status and stop-reason values keep the DesignOptPy underscores.
  The paragraph that starts "Option values and native result names" in the introduction of [README.md](README.md)
  states this rule and lists its exceptions, for example the Runge-Kutta method names and the distance names of SciPy.
- Rust identifiers follow the Rust case rules: `UpperCamelCase` for types and enum variants,
  and `snake_case` for modules, functions, and fields.
- Field names equal the DesignOptPy field names of the same component.
  Do not harmonize names across components. For example, point optimization uses `max_iterations`,
  and solution spaces use `maximum_iterations`, as their DesignOptPy components do.
- A choice is an enum. Its `as_str()` text, and its serde name when the enum derives serde,
  equal the DesignOptPy value exactly. `#[serde(rename_all = "kebab-case")]` gives the usual hyphenated spelling.
  `from_name` matches under the choice-name rule of `designopt_core::choice_names` and accepts no aliases.
  Check the set when the crate compiles: add `designopt_core::assert_choice_names!(Type)` beside an `ALL` list, or
  match on `designopt_core::choice!(text, ["a", "b"])`.
- Interfaces report the native names unchanged.
- When a DesignOptPy name is wrong, rename it in DesignOptPy first, in its own change, before the promotion.
  Add no alias (`AGENTS.md`, section "General Best Practices").

Theory: one spelling lets one batch table, workbook, saved record, or script mean the same in both implementations.
An alias would add a second spelling that one implementation accepts and the other rejects.

### Documentation and changelogs

- Document every new public Rust item: a short description, the numerical input and output domain,
  every input and output (optional ones too), the errors, and the result signals (`AGENTS.md`, section "Documentation").
  The static group builds the documentation with `cargo doc` and treats documentation warnings as errors
  (see [What each group establishes](qualification.md#what-each-group-establishes)).
- Update the crate README: method, options, result signals, and numeric domain.
  Remove or correct any statement that DesignOptRs lacks the behavior.
- No `xtask` group checks the targets of Markdown links. Check each changed link and heading fragment yourself.
  A fragment is the `#...` part of a link. It must match the GitHub heading anchor of its target
  (`designoptpy/CONTRIBUTING.md`, section "Documentation", gives the steps that build an anchor).
- Add an entry under `## Unreleased` of each changed crate and interface changelog. Follow the entry style of each file.
  Start the entry with "Result signal:" when an existing status, flag, or default changes.
- When the promotion spans several crates, also add a `###` subsection under `## Unreleased` of the workspace
  [CHANGELOG.md](CHANGELOG.md), as its existing subsections do.
- In DesignOptPy, the same change removes the marker (step 9) and records the promotion in the owning component changelog:
  the item is stable, and its counterpart is `<crate>::<path>`.
  Follow the changelog rules of `designoptpy/CONTRIBUTING.md`, section "Documentation":
  before the first release of a distribution, update its release summary; after that release, add an entry under `## Unreleased`.

### Interface exposure

- Apply the exposure rule of [README.md](README.md) (introduction and [Use C++ or Julia](README.md#use-c-or-julia)):
  - Python exposes native workflows, plotting, X-Ray, and scientific file and table input and output.
  - C++ and Julia expose core numerics, point optimization, regions, solution-space workflows, surrogate models,
    and truss analysis.
  - No interface exposes the quadrotor applications of the examples crate (`designopt_examples::applications`).
- A new option of a function that an interface already exposes must reach that interface.
- The Python interface is `crates/designopt-python`, the package in `python`, its stubs, its guides, and its tests.
  The foreign interfaces are `crates/designopt-bridge`, `crates/designopt-capi`, `cpp`, and `julia`.
- Interface tests check that values reach the native code. They do not repeat the reference-vector checks.
- The exposure can land in a later change. Until then, the interface README states the missing route.
  A missing route does not keep the Not yet in DesignOptRs marker on the DesignOptPy item.

Theory: the native counterpart fixes the contract, and its tests check the agreement with DesignOptPy.
An interface only transports values to that counterpart and back, so its tests check the transport.

## Change a promoted behavior

A contract change of a stable item lands in both implementations in one change. Make it in this order:

1. Change DesignOptPy.
2. Write the affected vector files again from the changed DesignOptPy.
3. Make DesignOptRs match.
4. Update the interfaces.

Rules:

- Give each changed component of both implementations a changelog entry.
  Start the entry with "Result signal:" when a status, flag, or default changes.
- Add a behavior test in each language that fails without the change.
- Do not change a stable item in one implementation only.
- A change that removes a counterpart puts the Not yet in DesignOptRs marker back on the DesignOptPy item.
  This needs a maintainer decision.
  `designoptpy/CONTRIBUTING.md`, section "Stability labels and promotion", describes how to record it.

Precedent: the expected-improvement clamp of the Bayesian optimization changed DesignOptPy first and DesignOptRs in the same change.
Its "Result signal:" entries are in `designoptpy/packages/designoptpy-point/CHANGELOG.md` and in
[the point changelog](crates/designopt-point/CHANGELOG.md#bayesian-optimization).

Theory: Stable does not promise that an interface never changes.
It promises that DesignOptPy and DesignOptRs change it together, with changelog entries in both.
A change in one implementation breaks the agreement that the vector files record.
The DesignOptRs tests then still pass against the old vectors, but they no longer protect the DesignOptPy behavior.
