# DesignOpt for Python

This directory is an idiomatic Python implementation of solution space
optimization (SSO). The public APIs use Python
naming, typed dataclasses, explicit protocols, sample-major NumPy arrays, and
injected random-number generators.

The project has two deliberately separate namespaces:

- `designopt` finds and studies feasible *regions* for engineering design,
  including box and component solution spaces, evaluators, surrogate models,
  product-family methods, and engineering utilities.
- `transparent_optimization` finds individual optima. Its intentionally small
  algorithms retain complete typed traces so that their behavior can be
  inspected and visualized consistently. It has no dependency on
  `designopt`, allowing it to become an independent project later.

The required dependencies are NumPy, SciPy, and Matplotlib. Scikit-learn is an
optional extra for specialized surrogate models; openpyxl is an optional extra
for Excel input. Pydantic is intentionally not used: these are internal,
trusted scientific objects, for which validated dataclasses provide a clearer
and lighter contract.

## Array conventions

Every collection of designs is a two-dimensional array with shape
`(n_samples, n_dimensions)`. A single design is a one-dimensional array with
shape `(n_dimensions,)`. Python indices are zero-based. Public functions do
not silently transpose column vectors, and stochastic APIs accept an explicit
`numpy.random.Generator`.

## Installation

Python 3.12 or newer is required. Install the core with `pip install .`, or
use `pip install ".[surrogates]"` for scikit-learn model adapters and
`pip install ".[excel]"` for workbook ingestion. The default installation has
only NumPy, SciPy, and Matplotlib as runtime dependencies.

## Development

From this directory:

```shell
python -m pip install -e .
python -m unittest discover -s tests -v
ruff check src tests examples tutorials
mypy src
```

The source tree is licensed under MIT OR Apache-2.0.
