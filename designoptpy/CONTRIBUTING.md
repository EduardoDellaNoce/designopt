# Contributing

Read [`AGENTS.md`](../AGENTS.md) first. It holds the repository rules for language, documentation, tests,
quality assurance, and reports. This guide adds what is specific to DesignOptPy.
Run every command from the `designoptpy` folder. The commands work in PowerShell and in common Unix shells.

## Set up

```shell
uv sync --locked --all-packages --group dev
```

`uv.lock` records one exact dependency solution for development and tests. Do not edit it by hand.
An installation from a package index uses the ranges in each `pyproject.toml` instead, not the lock.
To change a dependency, edit its range in the owning `pyproject.toml`, run `uv lock`, run the relevant tests,
and commit both files.

## Components and ownership

Library components live in `packages/designoptpy-*/`, and the X-Ray application lives in `apps/designoptpy-xray/`.
Each component has its own `pyproject.toml`, `src/designoptpy/<component>/`, `tests/`, licenses, and README.
Its wheel owns exactly one import subtree. Workspace tooling and examples stay outside the component archives.

```text
                 +-- point -- mdo
                 +-- surrogate
core ------------+-- sso -- xray app
                 +-- truss

designoptpy umbrella installs every component above
```

A dependency sits left of its consumer. Core owns the shared protocols and foundations.
Point, surrogate, SSO, and truss may depend on core but not on one another.
Multidisciplinary design optimization (MDO) uses point for its optimization problems and core for shared data.
No library imports the X-Ray application, and the application uses only SSO and core.
Import Linter checks these rules (contracts in `pyproject.toml`), so no dependency cycle between distributions can enter.

- Keep each change inside the owning component.
- Import across modules through the public `designoptpy.*` namespace.
- Do not add `designoptpy/__init__.py`. The separate distributions share the `designoptpy` prefix as a
  namespace package (PEP 420), and such a file in one wheel would hide the modules of the others.
- Shared evaluation and mapping contracts belong in `designoptpy.core`. Product-family design belongs in
  `designoptpy.sso.family`, and X-Ray computation belongs in `designoptpy.sso.xray`.
  The X-Ray application holds only the interactive controls, so another frontend can reuse the engine.
- No library module imports examples, development tooling, or an application.

## Code rules

These rules are not visible in a single file, so they are stated here:

- Store one design per row and one variable per column (sample-major arrays).
- Name the random-generator argument `rng`. A public entry point accepts a `numpy.random.Generator`,
  a nonnegative integer seed, or `None`, and converts it once with `numpy.random.default_rng`.
  A callback that receives the generator of a running method requires a Generator.
  Never change global random state, because it would couple unrelated calls.
- Return a precisely shaped empty result when the shape is known without evaluation. Still validate the inputs.
- Raise configuration, callback-contract, and data-validation errors. Return nonconvergence as a structured outcome.
  Do not detect a capability by catching broad exceptions.
- Keep a certified result apart from a search miss. A bounded search that finds nothing proves nothing,
  so never cache it as infeasibility and never use it to prune.
- Keep public records immutable. Keep mutable working state in an explicit service or session object.
- Resolve archive paths inside an explicit root and do not follow links out of it.
  Stage a multi-file update as one unit, restore the prior bytes after a handled failure,
  and never overwrite a collision silently.
- Put optional dependencies behind import errors that name the missing extra.
- License new source files, examples included, as MIT OR Apache-2.0.

## Tests

Put behavior tests in the `tests/` folder of the owning component. Put tests of example workflows in
`examples/tests` and cross-component contract tests in `tests/integration`.

Examples are made for a person: a default call runs the full study, saves a run folder below `RESULTS`, and shows
its figures. A test therefore opts out explicitly:

- Pass small budgets. A long example defines a module constant `FAST_FIRST_RUN`, and its script accepts
  `--fast-first-run`.
- Pass `results_folder=None`, or a temporary folder such as `tmp_path` when the test checks the run record.
- Pass `show_figures=False` where the function has that option.

The standalone test discovers scripts recursively under `examples`, outside `tests`.
Start each support module name with `_` so the test skips it.
The test runs each script in a temporary folder and checks that it reports a run folder.
It passes `--no-show`, `--no-gif` and `--fast-first-run` where supported.
Two guards catch a missed opt-out: the root `conftest.py` sets `MPLBACKEND=Agg`, and `examples/tests/conftest.py`
sets the offscreen Qt platform. A component whose tests create pyplot figures has a `tests/conftest.py`
that closes them. The component source archive contains that file, so a standalone test run closes them too.

## Documentation

Write NumPy-style docstrings (PEP 257) with `Parameters`, `Returns` or `Yields`, and `Raises` when they apply.
Verify each `Raises` entry against the code. [`AGENTS.md`](../AGENTS.md) gives the content rules.

The `repository-policy` stage of the static checks renders every authored Markdown file.
It checks local links and heading fragments. It skips a link that resolves outside the `designoptpy` folder,
because the pre-release candidate copies only that folder. For the same reason, refer to a DesignOptRs file in
plain text: give the path from the repository root and the section name in quotation marks.

A fragment (the `#...` part of a link) must equal the GitHub heading identifier:
lowercase the heading, remove characters other than letters, digits, underscores, hyphens, and spaces,
and replace each space with a hyphen. For example, `Inputs & outputs` becomes `#inputs--outputs`.
A repeated heading gets a numeric suffix, such as `-1`.

Record each user-visible change as one short entry in [CHANGELOG.md](CHANGELOG.md), under a `## Unreleased` heading at the top. Add that heading when it is missing.
Call out tightened validation and changed result signals explicitly.

## Stability labels and promotion

DesignOptPy is the reference implementation. DesignOptRs, in the `designoptrs` folder, takes over a confirmed
behavior in a step called a promotion. The [workspace README](README.md#stability-labels) defines the labels
Stable, Not yet in DesignOptRs, and Python only, and what each label promises.
The promotion checklist is the section "Promote a DesignOptPy behavior" of `designoptrs/CONTRIBUTING.md`.
A change to a stable item follows its section "Change a promoted behavior": both implementations change together,
DesignOptPy first.

A marker is the documentation text of a label. A stable item has no marker.

- In a docstring, the marker is the paragraph directly after the summary line. It starts with one of these texts:
  - `Not yet in DesignOptRs: this contract can change in DesignOptPy alone.`
  - `Not yet in DesignOptRs: the DesignOptRs counterpart is incomplete (<what is missing>). This contract can change in DesignOptPy alone.`
  - `Python only: this adapter wraps <SciPy, scikit-learn, or SymPy>. DesignOptRs fills this role with its native <algorithm> and has no counterpart.`
- Mark the smallest element without a counterpart. A module marker covers the whole module, and a class marker covers its members.
  For a parameter, attribute, or result field, the marker starts its description.
- Markers live only in docstrings, so `help()` shows them. READMEs do not repeat them.
- Do not keep a list of marked items. A search for `Not yet in DesignOptRs:` or `Python only:` finds them.

A change that adds a public item without a counterpart adds its marker. Only the change that merges the
DesignOptRs counterpart removes a Not yet in DesignOptRs marker. A marker on a stable item needs a maintainer decision.

## Local checks

Run focused tests while you edit:

```shell
uv run python run_all_tests.py packages/designoptpy-core/tests
```

Before review, run the static checks and the strict behavior suite on the same source. Both must pass:

```shell
uv run python run_local_quality_checks.py
uv run python run_all_tests.py --fail-on-skips
```

Each run writes its reports to a new `.artifacts/YYYY-MM-DD-HH-MM-SS_<lane>/` folder and prints its path first.
The runners read files directly, so they need no Git metadata and include uncommitted work.

| Check | Command | What it protects |
| --- | --- | --- |
| Static checks | `run_local_quality_checks.py` | Ruff checks code style. The [repository policy](tooling/repository_policy.py) checks source and documentation rules, including subprocess timeouts in tests and local checks. Mypy checks types. Import Linter checks dependency directions after verifying the source paths. |
| Behavior tests | `run_all_tests.py` | Public behavior. `--fail-on-skips` removes ambient pytest settings and fails on any skipped or unexecuted test, so a pass means every selected test ran. The state guard (`tooling/pytest_state_guard.py`) fails a test that leaves global state changed and a run that writes workspace source. |
| Slow tests | `run_all_tests.py --markers slow --fail-on-skips` | Fresh-process imports and complete example scripts. The ordinary suite excludes them. |
| Method examples | `run_all_tests.py --method-examples --fail-on-skips` | Only the executable examples in point method docstrings. Ordinary test runs keep their usual selection. |
| Security | `run_security_checks.py` | Bandit, a credential-name check, and pip-audit of the locked requirements (needs network access). |
| Package candidate | `run_pre_release_checks.py` | The built wheels and source archives install and work in isolation. |

The static runner also compares public function and method signatures with NumPy-style `Parameters` sections.
Run `python -m tooling.docstring_parameters` for these warnings alone. They do not fail a check.
The `docstring_parameter_warnings` field in `local-quality-report.json` lists them.
It is null when no completed check log is available.
The [checker](tooling/docstring_parameters.py) allows grouped names and references to shared documentation.

The behavior runner runs pytest in its own process tree and kills the whole tree at the end.
No test process can then outlive the run. The run has no time limit.
`--rerun-failed` restores the last run's example collection, markers and strict mode, including strict mode set through the environment.
It runs only the failed tests.
In a strict run, a skipped test fails the run, so it is rerun too.
The runner also writes `test-timing.json` with the duration of each test file.
`--sample-profile <path>` samples the Python stack to show where test time goes.

The opt-in Git hook `.githooks/pre-commit` runs Ruff and the repository policy when a commit changes `designoptpy/`.
Turn it on once per clone with `git config core.hooksPath .githooks`.
The setting applies to every worktree of the clone, and each worktree runs its own copy of the hook.
The hook needs `designoptpy/.venv` and reads the working tree.
It warns when a staged file also has unstaged changes.
`git commit --no-verify` skips it once. It does not replace the checks above.
`--coverage` measures statement and branch coverage without a pass threshold.

The security exclusions `B101`, `B404`, and `B603` live in `run_security_checks.py`. Changing them needs security review.
The credential-name check exists because Bandit's password rules miss `api_key`, `apikey`, and `private_key`.
A pass shows only that these rules and the current advisory data found nothing.

Nox wraps the same runners in locked environments. Plain `uv run nox` runs only the static `quality` session.
The other sessions are `tests`, `slow`, `base_install`, `isolated`, `package`, `examples`, `matrix`,
`dependencies-minimum`, `dependencies-latest`, and `security`. A session whose Python interpreter is missing fails.
The `matrix` and dependency-range sessions install built wheels, so a file missing from a wheel fails them.

## Versions and releases

Use canonical PEP 440 versions, such as `0.2.0.dev0`, `0.2.0rc1`, and `0.2.0`.
Sibling requirements use compatible ranges, such as `>=0.1.0,<0.2`. A release at or above an upper limit
needs updated and qualified ranges in every consumer, the umbrella included.

1. Set the new version of each distribution: `uv version --package <distribution> <version> --no-sync`.
   The release workflow uploads every distribution, so each one needs a version that PyPI does not hold yet.
   Rename the `## Unreleased` heading of [CHANGELOG.md](CHANGELOG.md) to `## <version> - <date>`.
2. Qualify the candidate after the static checks and the behavior suite pass:

   ```shell
   uv run python run_pre_release_checks.py --release-support
   ```

   The run copies the current source into one private snapshot, so edits during the run do not change what it checks.
   It builds wheels and source archives, installs them in isolation, runs smoke tests and the slow tests,
   and checks the metadata. `--release-support` adds security, the supported Python versions, and the
   dependency-range edges. A skipped stage (`--skip-stage`) makes the run diagnostic, and it cannot pass.
   A failed stage stops the run. `--rerun-failed` then runs again from that stage, without the stages that passed.
   `pre-release-report.json` in the artifact folder records each stage. Use `--environment-root <short-parent>`
   when Windows paths become too long.
3. Push a tag `v<version>` from the qualified commit. The workflow `.github/workflows/release.yml` then builds every
   Python distribution of the repository, `designoptrs` and `designopt` included, and uploads it to PyPI.
   A manual run of the workflow uploads to TestPyPI. PyPI refuses a file name that it already holds.

A component source archive contains its own tests. To run them, extract it, install `.[all]` and pytest,
set `MPLBACKEND=Agg`, and run `python -m pytest tests -o addopts=`.
The archive does not contain the workspace `conftest.py`, which selects that backend.
