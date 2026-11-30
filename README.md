# DesignOpt for Python and Rust

DesignOpt selects design variables that meet requirements.
**Point optimization** searches for one best design.
**Solution Space Optimization (SSO)** searches for a region of acceptable designs, so that
later decisions keep freedom. A good design meets all performance requirements.
A valid design is good and also physically feasible.

This repository holds two independent implementations of the DesignOpt methods.
Each implementation is complete in its own folder. It has its own README, CHANGELOG,
LICENSE-MIT, LICENSE-APACHE, NOTICE, and quality checks.

| | DesignOptPy | DesignOptRs |
| --- | --- | --- |
| Folder | [`designoptpy/`](designoptpy/README.md) | [`designoptrs/`](designoptrs/README.md) |
| Language | Python 3.12 to 3.14 | Rust (edition 2024) |
| Packages | PyPI `designoptpy` (umbrella), `designoptpy-core`, `designoptpy-point`, `designoptpy-surrogate`, `designoptpy-sso`, `designoptpy-truss`, `designoptpy-xray` | crates `designopt-core`, `designopt-point`, `designopt-sso`, and others; PyPI `designoptrs`; Julia `DesignOptRsWrapper`; CMake `DesignOptRs` |
| Numerical basis | NumPy, SciPy, and Matplotlib; scikit-learn for surrogate models | Native Rust kernels with no Python runtime |
| Other languages | Python only | Python through PyO3; Julia and C++17 through one C application binary interface (ABI) |
| Box X-Ray | Desktop application with PySide6 and Matplotlib | Headless engine and an optional native desktop interface |
| Status | Reference implementation for names, defaults, and result signals; public items without a DesignOptRs counterpart are marked Not yet in DesignOptRs, and SciPy, scikit-learn, and SymPy adapters are marked Python only | Under active development; ports confirmed DesignOptPy behavior through the [promotion checklist](designoptrs/CONTRIBUTING.md#promote-a-designoptpy-behavior) |
| Start here | [Example navigation guide](designoptpy/examples/README.md) | [Native tutorials and applications](designoptrs/examples/README.md) |

## Choose an implementation

- Use DesignOptPy to learn the methods and to work in Python with Matplotlib figures and
  the PySide6 X-Ray application.
- Use DesignOptRs for native speed, for use from Julia or C++, or for a Python interface
  over native kernels.
- Use `pip install designopt` to install both Python distributions, `designoptpy` and
  `designoptrs`, with one command. The [`designopt`](designopt/README.md) meta-package holds no code.

The two implementations use the same option names and status names where both support a
feature. SSO batch tables and Box X-Ray workbooks use the same column names, option
names, and cell value rules, so both implementations read one file with the same meaning.
A column or option that only one implementation supports fails as an unknown name in the
other. The random number generators differ, so seeded stochastic runs give different
samples.

## Repository layout

```text
designoptpy/   DesignOptPy: packages/, apps/designoptpy-xray, examples/, tooling/
designoptrs/   DesignOptRs: crates/, examples/, python/designoptrs, julia/DesignOptRsWrapper, cpp/
designopt/     The designopt meta-package: installs designoptpy and designoptrs
AGENTS.md      Rules for documentation, tests, quality assurance, and terminology
```

## Contributing

Read [`AGENTS.md`](AGENTS.md) for the shared rules. Then read the development guide of the
implementation you change:

- DesignOptPy: [`designoptpy/CONTRIBUTING.md`](designoptpy/CONTRIBUTING.md)
- DesignOptRs: [`designoptrs/CONTRIBUTING.md`](designoptrs/CONTRIBUTING.md),
  [`designoptrs/README.md`](designoptrs/README.md#development), and
  [`designoptrs/qualification.md`](designoptrs/qualification.md)

Record each behavior change in the CHANGELOG of the implementation that owns it.
Community expectations are in [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

## License

DesignOptPy and DesignOptRs are licensed under MIT OR Apache-2.0, at your option.
The license texts are in [`LICENSE-MIT`](LICENSE-MIT) and [`LICENSE-APACHE`](LICENSE-APACHE).
Each implementation folder carries its own copies of these files and its own NOTICE file.
Third-party dependencies keep their own licenses.

The project started as an independent reimplementation of the algorithms of the
[LPL Optimization Toolbox](https://gitlab.lrz.de/lpl-tum-open/lpl-optimization-toolbox/lpl-optimization-toolbox).
[`third-party-notices/`](third-party-notices/README.md) records this origin and the upstream terms.
