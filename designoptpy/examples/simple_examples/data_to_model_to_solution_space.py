# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Learn a model from workbook data and find a box solution space or explore it in X-Ray.

Problem. The packaged workbook ``data/noisy_linear_data/NoisyLinearData.xlsx`` holds 100 data
rows of three design variables ``x1`` in [10, 20], ``x2`` in [20, 30], ``x3`` in [30, 40], and
two measured quantities of interest ``y1`` and ``y2``. The packaged X-Ray workbook
``data/noisy_linear_data/XRayInputNoisyLinearData.xlsx`` defines the problem: the design space
``[10, 20] x [20, 30] x [30, 40]``, the requirements ``260 <= y1 <= 275`` and
``550 <= y2 <= 600``, the projection pairs, and the display settings. The model has no
physical feasibility requirement, so a good design is valid.

Steps of :func:`run`:

1. Read the data workbook and the X-Ray workbook. The X-Ray workbook must declare the data
   columns in data order. The fit uses only the complete rows: the rows that are finite in
   every design and every measure column (``WorkbookModelData.complete_rows``).
2. Fit an affine linear model by least squares and cross-validate it with random folds, then
   refit it on all complete rows. Cross-validation predicts each row with a model that was
   fitted without that row's fold; the R-squared ``1 - sum((y - yhat)**2) / sum((y - mean(y))**2)``
   of these held-out predictions estimates the prediction quality.
3. Use the fitted model as a system: a bottom-up mapping gives its predictions to the solution
   space tools.
4. Write two records that hold numbers and text only: the model record (coefficients and
   training data) and the problem record (variables, quantities, pairs, and limits).
5. X-Ray branch (``use_xray=True``): evaluate the workbook projections of the fitted model and
   open the X-Ray window on them.
6. Box branch (``use_xray=False``, the default): search a seed design with the
   performance-score optimizer from the design-space midpoint, grow a box with box Solution
   Space Optimization (SSO) from the zero-volume box at the seed, and check the box against the
   reference relation of the packaged data.

Theory.

- A data row pairs one design with its measures. One nonfinite value leaves the row undefined,
  so the fit skips it (complete-case filtering).
- An affine model ``y = c0 + x @ c`` is a weighted sum of the design variables plus a constant.
  Least squares chooses the coefficients that minimize the squared residuals of the data.
  ``include_intercept=False`` drops ``c0`` and fits a linear model through the origin.
- Held-out R-squared near one means that the model explains most of the variation of new data.
- The requirements turn each prediction into signed deficits; a deficit at most zero meets
  its requirement.
- An X-Ray projection varies two variables over the design space and keeps the others inside
  the box. Its colors show good designs and the violated requirements.
- The seed only starts the search. Trimming keeps the trial box of the largest measure that
  excludes the bad samples, and no rule keeps the seed inside it, so the box can move away
  from the seed.

Reference check. The packaged data follow the reference relation
``y1_ref = 100 + x1 + 2 x2 + 3 x3`` and ``y2_ref = 200 + 4 x1 + 5 x2 + 6 x3`` (see
:func:`reference_relation`) within noise of at most 5 and 10. The box branch therefore checks
the box with new uniform designs evaluated by this relation, not by the fitted model. The check
runs only for the packaged data file with its packaged column split: other data have no known
system, and a check against an unrelated relation would be a false signal.

Records. ``model_record.json`` holds the coefficient array (intercept row first, then one row
per design variable; one column per measure), the intercept flag, the training arrays, and the
retained and excluded data rows. :meth:`LinearModelRecord.predict` rebuilds the predictions
``[1, x] @ coefficients`` (or ``x @ coefficients``) without the model class.
``problem_record.json`` holds the design variables, the quantities of interest, the parameters,
the plot pairs, the design space, and the performance limits. Finite numbers are JSON numbers;
an infinite or NaN number is ``{"state": "nonfinite", "value": "positive_infinity" |
"negative_infinity" | "nan"}``.

Limits. The solution spaces describe the model, not the physical system. A model can be
inaccurate outside its data. The box comes from finite samples. The seed allowance
``seed_max_evaluations`` caps the seed search, but not its preparation or final checks.

Output. A run prints the data, the problem, the cross-validation result, the record check, then
the X-Ray line or the seed, box, and reference-check lines, the record paths, and the elapsed
time. A default run records a new ``RESULTS/data_to_model_to_solution_space/<timestamp>`` run
folder below the current folder with ``Console Output.txt``, copies of both workbooks, the
two records, and the figures ``data_scatter.png``, ``cross_validation_predictions.png``,
``model_sections.png``, and (box branch) ``solution_box_projections.png``. The X-Ray branch
saves an ``XRay-<timestamp>`` export folder instead of the projection figure. Last, a saved run
writes ``Results.json``, the settings after defaults and the numerical outcomes in one strict
JSON file, and prints its path. The file names the two records and the export folder and does
not repeat them. After the run folder closes, the run shows the figures, then the X-Ray window,
and waits until the user closes them. ``run(results_folder=None, show_figures=False)`` writes no
file and draws no figure. The script accepts ``--no-save`` and ``--no-show``.

Interactive learning path: ``result = run(results_folder=None, show_figures=False)``, then
``result.model_record.predict([[15.0, 25.0, 35.0]])``. ``run(use_xray=True)`` opens the X-Ray
window on the fitted model. ``run(seed_max_evaluations=30)`` caps the seed search, which then
returns another seed.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import logging
import shutil
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import SurrogateMapping
from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_samples,
)
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.io.workbooks import WorkbookModelData, read_workbook_model_data
from designoptpy.core.validation import validate_integer
from designoptpy.point import EvaluationBudget, MappedOptimizationResult, optimize_performance_score
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    MappingEvaluator,
    SolutionSpacePurityEstimate,
    estimate_solution_space_purity,
    optimize_box,
)
from designoptpy.sso.xray import (
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRaySession,
    parse_xray_workbook,
)
from designoptpy.surrogate import CrossValidationResult, LinearSurrogate, cross_validate

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    # The type checker reads this import. At run time, only a run that builds a window
    # imports the X-Ray application.
    from designoptpy.xray import XRayController

type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None

DATA_FOLDER: Final[Path] = Path(__file__).resolve().parent / "data" / "noisy_linear_data"
DATA_FILE: Final[Path] = DATA_FOLDER / "NoisyLinearData.xlsx"
XRAY_FILE: Final[Path] = DATA_FOLDER / "XRayInputNoisyLinearData.xlsx"
MODEL_RECORD_FILE: Final[str] = "model_record.json"
PROBLEM_RECORD_FILE: Final[str] = "problem_record.json"

_ENTRY_TEXT_KEYS: Final[tuple[str, ...]] = ("name", "display_name", "description", "unit")
"""Text keys of every variable, quantity, and parameter entry of the problem record."""

_NONFINITE_NAMES: Final[dict[str, float]] = {
    "positive_infinity": np.inf,
    "negative_infinity": -np.inf,
    "nan": np.nan,
}


def reference_relation(designs: ArrayLike) -> FloatArray:
    """Return the affine reference relation behind the packaged noisy linear data.

    Parameters
    ----------
    designs : array_like of shape (n, 3)
        Finite designs ``[x1, x2, x3]``, one design per row.

    Returns
    -------
    FloatArray, shape (n, 2)
        ``y1_ref = 100 + x1 + 2 x2 + 3 x3`` and ``y2_ref = 200 + 4 x1 + 5 x2 + 6 x3``.

    Raises
    ------
    ValueError
        If ``designs`` is not a real matrix with three columns.

    Notes
    -----
    Every row of the packaged data lies within 4.90 of ``y1_ref`` and within 9.85 of
    ``y2_ref``, so the data behave as this relation plus bounded noise. The relation is
    known only for the packaged data.
    """
    samples = as_samples(designs, name="designs")
    if samples.shape[1] != 3:
        raise ValueError("designs must be a sample-major matrix with three columns")
    x1, x2, x3 = samples.T
    return np.column_stack(
        (100.0 + x1 + 2.0 * x2 + 3.0 * x3, 200.0 + 4.0 * x1 + 5.0 * x2 + 6.0 * x3)
    )


# JSON helpers of the two records. Each reader names the key of a malformed value.


def _json_number(value: float) -> JsonValue:
    """Return a finite number as a JSON float, or a nonfinite number as its tag.

    Parameters
    ----------
    value : float
        Real number.

    Returns
    -------
    JsonValue
        ``float(value)`` when finite, else ``{"state": "nonfinite", "value": <name>}`` with the
        name ``"positive_infinity"``, ``"negative_infinity"``, or ``"nan"``.
    """
    number = float(value)
    if np.isfinite(number):
        return number
    name = "nan" if np.isnan(number) else "positive_infinity" if number > 0 else "negative_infinity"
    return {"state": "nonfinite", "value": name}


def _json_matrix(values: FloatArray) -> JsonValue:
    """Return a matrix as nested JSON lists of numbers, one list per row.

    Parameters
    ----------
    values : FloatArray, shape (rows, columns)
        Real matrix.

    Returns
    -------
    JsonValue
        A list of rows; each row is a list of numbers or nonfinite tags.
    """
    return [[_json_number(value) for value in row] for row in values]


def _read_keys(data: Mapping[str, JsonValue], keys: tuple[str, ...], record: str) -> None:
    """Check that a JSON object has exactly the expected keys.

    Parameters
    ----------
    data : Mapping[str, JsonValue]
        JSON object.
    keys : tuple of str
        Expected keys.
    record : str
        Record or entry name for the error message.

    Raises
    ------
    ValueError
        If a key is missing or an unknown key is present.
    """
    if not isinstance(data, Mapping):
        raise ValueError(f"{record} must be a JSON object")
    missing = [key for key in keys if key not in data]
    unknown = sorted(key for key in data if key not in keys)
    if missing:
        raise ValueError(f"{record} has no key {missing[0]!r}")
    if unknown:
        raise ValueError(f"{record} has the unknown key {unknown[0]!r}")


def _read_object(value: JsonValue, key: str) -> dict[str, JsonValue]:
    """Return a JSON object value, or raise ``ValueError`` that names the key.

    Parameters
    ----------
    value : JsonValue
        Candidate JSON object.
    key : str
        Key of the value.

    Returns
    -------
    dict[str, JsonValue]
        The object.

    Raises
    ------
    ValueError
        If the value is not a JSON object.
    """
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a JSON object")
    return value


def _read_list(value: JsonValue, key: str) -> list[JsonValue]:
    """Return a JSON list value, or raise ``ValueError`` that names the key.

    Parameters
    ----------
    value : JsonValue
        Candidate JSON list.
    key : str
        Key of the value.

    Returns
    -------
    list[JsonValue]
        The list.

    Raises
    ------
    ValueError
        If the value is not a JSON list.
    """
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a JSON list")
    return value


def _read_text(value: JsonValue, key: str) -> str:
    """Return a JSON text value, or raise ``ValueError`` that names the key.

    Parameters
    ----------
    value : JsonValue
        Candidate text.
    key : str
        Key of the value.

    Returns
    -------
    str
        The text.

    Raises
    ------
    ValueError
        If the value is not text.
    """
    if not isinstance(value, str):
        raise ValueError(f"{key} must be text")
    return value


def _read_flag(value: JsonValue, key: str) -> bool:
    """Return a JSON Boolean value, or raise ``ValueError`` that names the key.

    Parameters
    ----------
    value : JsonValue
        Candidate Boolean.
    key : str
        Key of the value.

    Returns
    -------
    bool
        The Boolean.

    Raises
    ------
    ValueError
        If the value is not a JSON Boolean.
    """
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true or false")
    return value


def _read_number(value: JsonValue, key: str) -> float:
    """Return a JSON number or a nonfinite tag as a float.

    Parameters
    ----------
    value : JsonValue
        A JSON number (not a Boolean) or ``{"state": "nonfinite", "value": <name>}``.
    key : str
        Key of the value.

    Returns
    -------
    float
        The number. A tag gives positive infinity, negative infinity, or NaN.

    Raises
    ------
    ValueError
        If the value is neither a number nor a valid nonfinite tag.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if (
        isinstance(value, dict)
        and set(value) == {"state", "value"}
        and value["state"] == "nonfinite"
        and isinstance(value["value"], str)
        and value["value"] in _NONFINITE_NAMES
    ):
        return _NONFINITE_NAMES[value["value"]]
    raise ValueError(f"{key} must be a number or a nonfinite tag")


def _read_index(value: JsonValue, key: str) -> int:
    """Return a nonnegative JSON integer, or raise ``ValueError`` that names the key.

    Parameters
    ----------
    value : JsonValue
        Candidate integer.
    key : str
        Key of the value.

    Returns
    -------
    int
        The integer.

    Raises
    ------
    ValueError
        If the value is not a nonnegative JSON integer.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must hold nonnegative integers")
    return value


def _read_vector(value: JsonValue, key: str, size: int) -> FloatArray:
    """Return a JSON list of numbers as a vector of a given length.

    Parameters
    ----------
    value : JsonValue
        JSON list of numbers or nonfinite tags.
    key : str
        Key of the value.
    size : int
        Required length.

    Returns
    -------
    FloatArray, shape (size,)
        The numbers.

    Raises
    ------
    ValueError
        If the value is not a list of ``size`` numbers.
    """
    items = _read_list(value, key)
    if len(items) != size:
        raise ValueError(f"{key} must hold {size} numbers")
    return np.array([_read_number(item, key) for item in items], dtype=np.float64)


def _read_matrix(value: JsonValue, key: str, columns: int) -> FloatArray:
    """Return a JSON list of rows as a matrix with a given column count.

    Parameters
    ----------
    value : JsonValue
        JSON list of rows; each row is a list of numbers or nonfinite tags.
    key : str
        Key of the value.
    columns : int
        Required number of entries in each row.

    Returns
    -------
    FloatArray, shape (rows, columns)
        The numbers. An empty list gives a matrix with zero rows.

    Raises
    ------
    ValueError
        If a row is not a list of ``columns`` numbers.
    """
    rows = [_read_vector(row, key, columns) for row in _read_list(value, key)]
    return np.array(rows, dtype=np.float64).reshape(len(rows), columns)


def _read_names(value: JsonValue, key: str) -> tuple[str, ...]:
    """Return a JSON list of texts as a tuple.

    Parameters
    ----------
    value : JsonValue
        JSON list of texts.
    key : str
        Key of the value.

    Returns
    -------
    tuple of str
        The texts.

    Raises
    ------
    ValueError
        If the value is not a list of texts.
    """
    return tuple(_read_text(item, key) for item in _read_list(value, key))


def _read_header(data: Mapping[str, JsonValue], record: str) -> None:
    """Check the ``record`` and ``version`` keys of a record file.

    Parameters
    ----------
    data : Mapping[str, JsonValue]
        JSON object of the record.
    record : str
        Expected ``record`` text, for example ``"linear-model"``.

    Raises
    ------
    ValueError
        If ``record`` or ``version`` has another value.
    """
    if data.get("record") != record:
        raise ValueError(f"record must be {record!r}")
    version = data.get("version")
    if isinstance(version, bool) or version != 1:
        raise ValueError("version must be 1")


def _color_text(color: tuple[float, float, float]) -> str:
    """Return a red-green-blue color as lowercase ``#rrggbb`` text.

    Parameters
    ----------
    color : tuple of float
        Channels in ``[0, 1]``.

    Returns
    -------
    str
        Each channel as ``round(255 * channel)`` in two hexadecimal digits.
    """
    return "#" + "".join(f"{round(255 * channel):02x}" for channel in color)


def _read_color(value: JsonValue, key: str) -> tuple[float, float, float]:
    """Return ``#rrggbb`` text as a red-green-blue color with channels in ``[0, 1]``.

    Parameters
    ----------
    value : JsonValue
        Text ``#rrggbb`` with hexadecimal digits in either letter case.
    key : str
        Key of the value.

    Returns
    -------
    tuple of float
        Each channel as ``digits / 255``.

    Raises
    ------
    ValueError
        If the value is not ``#`` followed by six hexadecimal digits.
    """
    text = _read_text(value, key)
    try:
        channels = [int(text[index : index + 2], 16) for index in (1, 3, 5)]
    except ValueError:
        channels = []
    if len(text) != 7 or not text.startswith("#") or len(channels) != 3:
        raise ValueError(f"{key} must be #rrggbb text")
    return (channels[0] / 255, channels[1] / 255, channels[2] / 255)


@dataclass(frozen=True, slots=True, eq=False)
class LinearModelRecord(ImmutableArrayRecord):
    """Store a fitted linear model as numbers and text, so it predicts without the model class.

    Attributes
    ----------
    include_intercept : bool
        Whether the first coefficient row is a constant term.
    design_variable_names, measure_names : tuple of str
        Names of the ``D`` design columns and the ``M`` measure columns.
    coefficients : FloatArray, shape (D + include_intercept, M)
        Intercept row first (when present), then one row per design variable.
    training_design_samples : FloatArray, shape (N, D)
        Designs of the fit, one row per retained data row.
    training_measures : FloatArray, shape (N, M)
        Measures of the fit, aligned with the designs.
    retained_rows : IntArray, shape (N,)
        Ascending zero-based data rows used in the fit.
    excluded_rows : IntArray
        Ascending zero-based data rows with a NaN or infinite value. Together with
        ``retained_rows``, they hold every data row once.
    """

    include_intercept: bool
    design_variable_names: tuple[str, ...]
    measure_names: tuple[str, ...]
    coefficients: FloatArray
    training_design_samples: FloatArray
    training_measures: FloatArray
    retained_rows: IntArray
    excluded_rows: IntArray

    @classmethod
    def from_model(
        cls, model: LinearSurrogate, data: WorkbookModelData, retained: BoolArray
    ) -> LinearModelRecord:
        """Return the record of a linear model fitted to the retained rows of a data set.

        Parameters
        ----------
        model : LinearSurrogate
            Fitted model. Its coefficients and training arrays are copied.
        data : WorkbookModelData
            Data set whose column names and row count the record takes.
        retained : BoolArray, shape (n_rows,)
            True for each data row used in the fit.

        Returns
        -------
        LinearModelRecord
            ``retained_rows = flatnonzero(retained)`` and ``excluded_rows`` the others.

        Raises
        ------
        ValueError
            If the model is not fitted, its training row count differs from the retained row
            count (a model fitted to other rows), its coefficient array does not fit the data
            columns and the intercept flag, or ``retained`` does not have one entry per row.
        """
        if model.coefficients is None or model.design_samples is None or model.measures is None:
            raise ValueError("the model is not fitted")
        mask = np.asarray(retained, dtype=bool)
        if mask.shape != (data.design_samples.shape[0],):
            raise ValueError("retained must hold one entry per data row")
        if model.design_samples.shape[0] != int(np.count_nonzero(mask)):
            raise ValueError("the model training row count differs from the retained row count")
        include_intercept = bool(model.include_intercept)
        expected = (len(data.design_variable_names) + include_intercept, len(data.measure_names))
        if model.coefficients.shape != expected:
            raise ValueError("the model coefficients do not fit the data columns")
        return cls(
            include_intercept=include_intercept,
            design_variable_names=data.design_variable_names,
            measure_names=data.measure_names,
            coefficients=model.coefficients,
            training_design_samples=model.design_samples,
            training_measures=model.measures,
            retained_rows=np.flatnonzero(mask).astype(np.int64),
            excluded_rows=np.flatnonzero(~mask).astype(np.int64),
        )

    def predict(self, design_samples: ArrayLike) -> FloatArray:
        """Return the model predictions of designs from the stored coefficients.

        Parameters
        ----------
        design_samples : array_like of shape (n, D)
            Finite designs, one design per row.

        Returns
        -------
        FloatArray, shape (n, M)
            ``[1, x] @ coefficients`` with an intercept, else ``x @ coefficients``.

        Raises
        ------
        ValueError
            If the designs are not a matrix with ``D`` columns or hold a nonfinite value.
        """
        designs = as_samples(design_samples, name="design_samples")
        if designs.shape[1] != len(self.design_variable_names):
            raise ValueError(f"design_samples must have {len(self.design_variable_names)} columns")
        if not np.all(np.isfinite(designs)):
            raise ValueError("design_samples must be finite")
        if self.include_intercept:
            designs = np.column_stack((np.ones(designs.shape[0]), designs))
        return np.asarray(designs @ self.coefficients, dtype=np.float64)

    def to_json(self) -> dict[str, JsonValue]:
        """Return the record in the shared ``model_record.json`` layout.

        No explicit inputs.

        Returns
        -------
        dict[str, JsonValue]
            Keys ``record`` (``"linear-model"``), ``version`` (1), ``include_intercept``,
            ``design_variable_names``, ``measure_names``, ``coefficients``,
            ``training_design_samples``, ``training_measures``, ``retained_rows``, and
            ``excluded_rows``. Matrices are lists of rows. Real values are JSON floats, and
            row indices are JSON integers.
        """
        return {
            "record": "linear-model",
            "version": 1,
            "include_intercept": self.include_intercept,
            "design_variable_names": list(self.design_variable_names),
            "measure_names": list(self.measure_names),
            "coefficients": _json_matrix(self.coefficients),
            "training_design_samples": _json_matrix(self.training_design_samples),
            "training_measures": _json_matrix(self.training_measures),
            "retained_rows": [int(row) for row in self.retained_rows],
            "excluded_rows": [int(row) for row in self.excluded_rows],
        }

    @classmethod
    def from_json(cls, data: Mapping[str, JsonValue]) -> LinearModelRecord:
        """Return the record of a ``model_record.json`` object, after checking every key.

        Parameters
        ----------
        data : Mapping[str, JsonValue]
            JSON object in the layout of :meth:`to_json`.

        Returns
        -------
        LinearModelRecord
            The record.

        Raises
        ------
        ValueError
            If ``record`` or ``version`` differs, a key is missing or unknown, an array has
            the wrong shape, a coefficient or training value is not finite, or the retained and
            excluded rows are not ascending, disjoint, and together every index of
            ``[0, N)``. The message names the key.
        """
        keys = (
            "record",
            "version",
            "include_intercept",
            "design_variable_names",
            "measure_names",
            "coefficients",
            "training_design_samples",
            "training_measures",
            "retained_rows",
            "excluded_rows",
        )
        _read_keys(data, keys, "model record")
        _read_header(data, "linear-model")
        include_intercept = _read_flag(data["include_intercept"], "include_intercept")
        variables = _read_names(data["design_variable_names"], "design_variable_names")
        measures = _read_names(data["measure_names"], "measure_names")
        coefficients = _read_matrix(data["coefficients"], "coefficients", len(measures))
        if coefficients.shape[0] != len(variables) + include_intercept:
            raise ValueError("coefficients must have one row per term")
        designs = _read_matrix(
            data["training_design_samples"], "training_design_samples", len(variables)
        )
        training_measures = _read_matrix(
            data["training_measures"], "training_measures", len(measures)
        )
        if training_measures.shape[0] != designs.shape[0]:
            raise ValueError("training_measures must have one row per training design")
        for key, values in (
            ("coefficients", coefficients),
            ("training_design_samples", designs),
            ("training_measures", training_measures),
        ):
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{key} must be finite")
        retained = [
            _read_index(item, "retained_rows")
            for item in _read_list(data["retained_rows"], "retained_rows")
        ]
        excluded = [
            _read_index(item, "excluded_rows")
            for item in _read_list(data["excluded_rows"], "excluded_rows")
        ]
        if len(retained) != designs.shape[0]:
            raise ValueError("retained_rows must hold one index per training row")
        for key, rows in (("retained_rows", retained), ("excluded_rows", excluded)):
            if any(later <= earlier for earlier, later in itertools.pairwise(rows)):
                raise ValueError(f"{key} must be strictly ascending")
        if sorted(retained + excluded) != list(range(len(retained) + len(excluded))):
            raise ValueError("retained_rows and excluded_rows must partition the data rows")
        return cls(
            include_intercept=include_intercept,
            design_variable_names=variables,
            measure_names=measures,
            coefficients=coefficients,
            training_design_samples=designs,
            training_measures=training_measures,
            retained_rows=np.array(retained, dtype=np.int64),
            excluded_rows=np.array(excluded, dtype=np.int64),
        )


@dataclass(frozen=True, slots=True, eq=False)
class XRayProblemRecord(ImmutableArrayRecord):
    """Store an X-Ray problem definition as numbers and text.

    Attributes
    ----------
    design_variables : tuple of DesignVariable
        Variables in model column order, with their design and solution-box intervals.
    quantities_of_interest : tuple of QuantityOfInterest
        Quantities in model output order, with limits, activity, and display settings.
    parameters : tuple of DesignParameter
        Constant parameters of a function evaluator.
    desired_pairs : tuple of tuple of int
        Zero-based variable pairs of the projections.
    design_space : Box
        Design-variable bounds.
    performance_lower, performance_upper : FloatArray, shape (M,)
        Limits of the quantities of interest; an infinite limit removes that side.
    """

    design_variables: tuple[DesignVariable, ...]
    quantities_of_interest: tuple[QuantityOfInterest, ...]
    parameters: tuple[DesignParameter, ...]
    desired_pairs: tuple[tuple[int, int], ...]
    design_space: Box
    performance_lower: FloatArray
    performance_upper: FloatArray

    @classmethod
    def from_domain(cls, domain: XRayDomain) -> XRayProblemRecord:
        """Return the problem record of an X-Ray domain.

        Parameters
        ----------
        domain : XRayDomain
            Domain, for example from :func:`designoptpy.sso.xray.parse_xray_workbook`.

        Returns
        -------
        XRayProblemRecord
            Its variables, quantities, parameters, pairs, design space, and limits. The
            evaluator and the display options are not part of the record.
        """
        quantities = tuple(domain.quantities_of_interest)
        return cls(
            design_variables=tuple(domain.variables),
            quantities_of_interest=quantities,
            parameters=tuple(domain.parameters),
            desired_pairs=tuple((int(a), int(b)) for a, b in domain.desired_pairs),
            design_space=domain.design_space,
            performance_lower=np.array([q.lower for q in quantities], dtype=np.float64),
            performance_upper=np.array([q.upper for q in quantities], dtype=np.float64),
        )

    def to_json(self) -> dict[str, JsonValue]:
        """Return the record in the shared ``problem_record.json`` layout.

        No explicit inputs.

        Returns
        -------
        dict[str, JsonValue]
            Keys ``record`` (``"xray-problem"``), ``version`` (1), ``design_variables``,
            ``quantities_of_interest``, ``parameters``, ``desired_pairs``, ``design_space``,
            and ``performance_limits``. Each entry holds its effective display name, colors
            are lowercase ``#rrggbb`` text, and empty text is ``""``.
        """
        return {
            "record": "xray-problem",
            "version": 1,
            "design_variables": [
                {
                    "name": variable.name,
                    "display_name": variable.display_name or variable.name,
                    "description": variable.description,
                    "unit": variable.unit,
                    "lower": _json_number(variable.lower),
                    "upper": _json_number(variable.upper),
                    "box_lower": _json_number(variable.box_lower),
                    "box_upper": _json_number(variable.box_upper),
                }
                for variable in self.design_variables
            ],
            "quantities_of_interest": [
                {
                    "name": quantity.name,
                    "display_name": quantity.display_name or quantity.name,
                    "description": quantity.description,
                    "unit": quantity.unit,
                    "lower": _json_number(quantity.lower),
                    "upper": _json_number(quantity.upper),
                    "active": quantity.active,
                    "violation_text": quantity.violation_text,
                    "violation_color": _color_text(quantity.violation_color),
                }
                for quantity in self.quantities_of_interest
            ],
            "parameters": [
                {
                    "name": parameter.name,
                    "display_name": parameter.display_name or parameter.name,
                    "description": parameter.description,
                    "unit": parameter.unit,
                    "value": _json_number(parameter.value),
                }
                for parameter in self.parameters
            ],
            "desired_pairs": [[a, b] for a, b in self.desired_pairs],
            "design_space": {
                "lower": [_json_number(value) for value in self.design_space.lower],
                "upper": [_json_number(value) for value in self.design_space.upper],
            },
            "performance_limits": {
                "lower": [_json_number(value) for value in self.performance_lower],
                "upper": [_json_number(value) for value in self.performance_upper],
            },
        }

    @classmethod
    def from_json(cls, data: Mapping[str, JsonValue]) -> XRayProblemRecord:
        """Return the record of a ``problem_record.json`` object, after checking every key.

        Parameters
        ----------
        data : Mapping[str, JsonValue]
            JSON object in the layout of :meth:`to_json`.

        Returns
        -------
        XRayProblemRecord
            The record.

        Raises
        ------
        ValueError
            If ``record`` or ``version`` differs, a key is missing or unknown, an entry is
            invalid for its X-Ray record type, a pair index is outside the variables, or the
            design space or the performance limits differ from the bounds of the entries.
            The message names the key.
        """
        keys = (
            "record",
            "version",
            "design_variables",
            "quantities_of_interest",
            "parameters",
            "desired_pairs",
            "design_space",
            "performance_limits",
        )
        _read_keys(data, keys, "problem record")
        _read_header(data, "xray-problem")
        variables: list[DesignVariable] = []
        for index, item in enumerate(_read_list(data["design_variables"], "design_variables")):
            key = f"design_variables[{index}]"
            entry = _read_object(item, key)
            _read_keys(
                entry,
                (*_ENTRY_TEXT_KEYS, "lower", "upper", "box_lower", "box_upper"),
                key,
            )
            try:
                variables.append(
                    DesignVariable(
                        name=_read_text(entry["name"], f"{key}.name"),
                        lower=_read_number(entry["lower"], f"{key}.lower"),
                        upper=_read_number(entry["upper"], f"{key}.upper"),
                        box_lower=_read_number(entry["box_lower"], f"{key}.box_lower"),
                        box_upper=_read_number(entry["box_upper"], f"{key}.box_upper"),
                        display_name=_read_text(entry["display_name"], f"{key}.display_name"),
                        description=_read_text(entry["description"], f"{key}.description"),
                        unit=_read_text(entry["unit"], f"{key}.unit"),
                    )
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"{key}: {error}") from error
        quantities: list[QuantityOfInterest] = []
        for index, item in enumerate(
            _read_list(data["quantities_of_interest"], "quantities_of_interest")
        ):
            key = f"quantities_of_interest[{index}]"
            entry = _read_object(item, key)
            _read_keys(
                entry,
                (
                    *_ENTRY_TEXT_KEYS,
                    "lower",
                    "upper",
                    "active",
                    "violation_text",
                    "violation_color",
                ),
                key,
            )
            try:
                quantities.append(
                    QuantityOfInterest(
                        name=_read_text(entry["name"], f"{key}.name"),
                        lower=_read_number(entry["lower"], f"{key}.lower"),
                        upper=_read_number(entry["upper"], f"{key}.upper"),
                        active=_read_flag(entry["active"], f"{key}.active"),
                        display_name=_read_text(entry["display_name"], f"{key}.display_name"),
                        description=_read_text(entry["description"], f"{key}.description"),
                        unit=_read_text(entry["unit"], f"{key}.unit"),
                        violation_color=_read_color(
                            entry["violation_color"], f"{key}.violation_color"
                        ),
                        violation_text=_read_text(entry["violation_text"], f"{key}.violation_text"),
                    )
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"{key}: {error}") from error
        parameters: list[DesignParameter] = []
        for index, item in enumerate(_read_list(data["parameters"], "parameters")):
            key = f"parameters[{index}]"
            entry = _read_object(item, key)
            _read_keys(entry, (*_ENTRY_TEXT_KEYS, "value"), key)
            try:
                parameters.append(
                    DesignParameter(
                        name=_read_text(entry["name"], f"{key}.name"),
                        value=_read_number(entry["value"], f"{key}.value"),
                        display_name=_read_text(entry["display_name"], f"{key}.display_name"),
                        description=_read_text(entry["description"], f"{key}.description"),
                        unit=_read_text(entry["unit"], f"{key}.unit"),
                    )
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"{key}: {error}") from error
        pairs: list[tuple[int, int]] = []
        for item in _read_list(data["desired_pairs"], "desired_pairs"):
            pair = [
                _read_index(value, "desired_pairs") for value in _read_list(item, "desired_pairs")
            ]
            if len(pair) != 2 or pair[0] == pair[1] or max(pair) >= len(variables):
                raise ValueError("desired_pairs must hold pairs of two different variable indices")
            pairs.append((pair[0], pair[1]))
        space = _read_object(data["design_space"], "design_space")
        _read_keys(space, ("lower", "upper"), "design_space")
        lower = _read_vector(space["lower"], "design_space.lower", len(variables))
        upper = _read_vector(space["upper"], "design_space.upper", len(variables))
        if not (
            np.array_equal(lower, [v.lower for v in variables])
            and np.array_equal(upper, [v.upper for v in variables])
        ):
            raise ValueError("design_space must equal the design-variable bounds")
        limits = _read_object(data["performance_limits"], "performance_limits")
        _read_keys(limits, ("lower", "upper"), "performance_limits")
        performance_lower = _read_vector(
            limits["lower"], "performance_limits.lower", len(quantities)
        )
        performance_upper = _read_vector(
            limits["upper"], "performance_limits.upper", len(quantities)
        )
        if not (
            np.array_equal(performance_lower, [q.lower for q in quantities])
            and np.array_equal(performance_upper, [q.upper for q in quantities])
        ):
            raise ValueError("performance_limits must equal the quantity-of-interest limits")
        return cls(
            design_variables=tuple(variables),
            quantities_of_interest=tuple(quantities),
            parameters=tuple(parameters),
            desired_pairs=tuple(pairs),
            design_space=Box(lower, upper),
            performance_lower=performance_lower,
            performance_upper=performance_upper,
        )


@dataclass(frozen=True, slots=True, eq=False)
class DataToSolutionSpaceResult(ImmutableArrayRecord):
    """Store the data, the fitted model, the records, and the solution space of one run.

    Attributes
    ----------
    data : WorkbookModelData
        All data rows of the data workbook, with their column names.
    cross_validation : CrossValidationResult
        Held-out predictions and metrics; ``.model`` is the model refitted on all retained
        rows.
    model_record : LinearModelRecord
        Numbers-and-text record of the fitted model.
    problem_record : XRayProblemRecord
        Numbers-and-text record of the X-Ray problem.
    domain : XRayDomain
        Domain of the X-Ray workbook, configured with the fitted model as its evaluator.
    optimum : MappedOptimizationResult or None
        Seed search result. ``None`` in the X-Ray branch.
    solution_space : BoxOptimizationResult or None
        Box SSO result. ``None`` in the X-Ray branch.
    validation : SolutionSpacePurityEstimate or None
        Reference check of the box with new uniform designs. ``None`` in the X-Ray branch and
        for data other than the packaged data with its packaged column split.
    session : XRaySession or None
        X-Ray session with the evaluated projections. ``None`` in the box branch.
    controller : XRayController or None
        Open controller of the X-Ray window when ``keep_figures`` is true in the X-Ray branch,
        otherwise ``None``.
    saved_directory : Path or None
        X-Ray export folder inside the run folder. ``None`` in the box branch or without a
        run folder.
    elapsed_seconds : float
        Time from the start of :func:`run` to the end of the figures, in seconds, measured
        with ``time.perf_counter``. It excludes the time that a window stays open.
    """

    data: WorkbookModelData
    cross_validation: CrossValidationResult
    model_record: LinearModelRecord
    problem_record: XRayProblemRecord
    domain: XRayDomain = field(metadata={"immutable": "opaque"})
    optimum: MappedOptimizationResult | None
    solution_space: BoxOptimizationResult | None
    validation: SolutionSpacePurityEstimate | None
    session: XRaySession | None = field(metadata={"immutable": "opaque"})
    controller: XRayController | None = field(metadata={"immutable": "opaque"})
    saved_directory: Path | None
    elapsed_seconds: float


def _child_generator(generator: np.random.Generator) -> np.random.Generator:
    """Return a new random generator seeded with one integer drawn from ``generator``.

    Parameters
    ----------
    generator : numpy.random.Generator
        Run generator. It advances by one draw.

    Returns
    -------
    numpy.random.Generator
        New generator seeded with one integer in ``[0, 2**63 - 1)``.

    Notes
    -----
    The X-Ray controller derives one such child generator for each computation. The direct
    session path uses the same rule, so a run draws the same projection samples whether it
    saves, shows, or keeps a window or does none of these.
    """
    return np.random.default_rng(int(generator.integers(0, np.iinfo(np.int64).max)))


def _flag(value: object, name: str) -> bool:
    """Return a Boolean keyword, or raise ``TypeError`` that names it.

    Parameters
    ----------
    value : object
        Candidate truth value.
    name : str
        Keyword name for the error message.

    Returns
    -------
    bool
        The value itself.

    Raises
    ------
    TypeError
        If the value is not a Python Boolean.
    """
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


def _format_numbers(values: ArrayLike) -> str:
    """Return numbers as ``[a, b, ...]`` text with four significant digits.

    Parameters
    ----------
    values : array_like
        Real numbers.

    Returns
    -------
    str
        The bracketed, comma-separated list.
    """
    return "[" + ", ".join(f"{value:.4g}" for value in np.ravel(values)) + "]"


def run(
    *,
    data_file: str | Path = DATA_FILE,
    quantity_columns: Sequence[int] = (3, 4),
    xray_file: str | Path = XRAY_FILE,
    include_intercept: bool = True,
    cross_validation_folds: int | Sequence[int] = 5,
    use_xray: bool = False,
    iterations_per_phase: int = 20,
    samples_per_iteration: int = 100,
    seed_max_evaluations: int | None = None,
    validation_samples: int = 5_000,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> DataToSolutionSpaceResult:
    """Fit a model to workbook data, record it, and find or explore its solution space.

    The function reads both workbooks, cross-validates and fits an affine linear model on the
    complete rows, writes the model and problem records, and then either explores the model in
    X-Ray or grows a box solution space from an optimized seed. It prints each result as it
    occurs. The module docstring states the problem, the steps, the theory, and the limits.

    Parameters
    ----------
    data_file : str | pathlib.Path, default=DATA_FILE
        An ``.xlsx`` or ``.ods`` data workbook with one header row of column names. The
        default is the packaged ``NoisyLinearData.xlsx``.
    quantity_columns : sequence of int, default=(3, 4)
        Unique zero-based columns of the measures; the other columns are design variables.
        The reader checks that each column exists.
    xray_file : str | pathlib.Path, default=XRAY_FILE
        An ``.xlsx`` or ``.ods`` Box X-Ray workbook that declares the data columns in data
        order: the design variables, then the quantities of interest. The default is the
        packaged ``XRayInputNoisyLinearData.xlsx``. Its file name must differ from the name
        of ``data_file`` (letter case ignored), because both are copied into the run folder.
    include_intercept : bool, default=True
        Fit an affine model with a constant term. False fits a linear model through the origin.
    cross_validation_folds : int or sequence of int, default=5
        Number of random folds, an integer in ``[2, complete rows]``, or one positive fold
        label per data row. A label sequence is subset to the complete rows before the fit.
    use_xray : bool, default=False
        Explore the fitted model in X-Ray instead of computing a box.
    iterations_per_phase : int, default=20
        Nonnegative number of iterations of each SSO phase, exploration and consolidation.
    samples_per_iteration : int, default=100
        Positive number of sampled designs of each SSO iteration.
    seed_max_evaluations : int or None, default=None
        Positive model-row budget of the seed search, ``EvaluationBudget(total=...)``. None
        sets no budget. The budget does not cover the preparation and final checks of the
        workflow.
    validation_samples : int, default=5000
        Positive number of new uniform designs of the reference check.
    rng : numpy.random.Generator | int | None, default=4
        Random generator of the folds, the SSO search, the projections, and the reference
        check, converted once by ``numpy.random.default_rng``. An integer seed gives a
        reproducible run, a Generator advances, and None draws fresh operating-system entropy.
    results_folder : str | pathlib.Path | None, default="RESULTS"
        Parent of a new ``<results_folder>/data_to_model_to_solution_space/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder holds
        ``Console Output.txt``, copies of both workbooks, ``model_record.json``,
        ``problem_record.json``, the Portable Network Graphics (PNG) figures, in the X-Ray
        branch an ``XRay-<timestamp>`` export folder, and last ``Results.json`` with the
        settings and the numerical outcomes. ``Results.json`` names the records and the export
        folder and does not repeat the model, the problem, or the samples. None writes no file.
    show_figures : bool, default=True
        Show the figures and then the X-Ray window after the run folder closes. Without
        ``keep_figures``, the call waits until the user closes each of them.
    keep_figures : bool, default=False
        Keep the figures and the X-Ray window open after the call returns; the kept window is
        ``result.controller``. With ``show_figures``, they open without waiting.

    Returns
    -------
    DataToSolutionSpaceResult
        The data, the cross-validation result with the fitted model, both records, the
        domain, the seed search and the box (box branch), the reference check, the X-Ray
        session, controller, and export folder (X-Ray branch), and the elapsed time.

    Raises
    ------
    TypeError
        If a count is not an integer (a Boolean or a float such as ``3.0`` is not a count),
        or a flag is not a Boolean.
    ValueError
        If a keyword is outside its domain, a workbook cannot be read, the X-Ray workbook
        does not declare the data columns in data order, the two workbooks have the same file
        name, or fewer complete rows than folds remain. The checks run before the run folder
        is created, so an invalid call writes no file.
    RuntimeError
        If cross-validation returns no refitted linear model (a library defect).

    Notes
    -----
    With ``results_folder=None`` and both figure options false, no figure is drawn and the
    X-Ray branch evaluates its projections directly through the session, without the X-Ray
    application. A figure that fails to draw or save is closed before the error propagates;
    a failed run releases its X-Ray window.
    """
    started = time.perf_counter()
    # Check every input before the run folder exists, so an invalid call creates no folder.
    validation_samples = validate_integer(validation_samples, "validation_samples", minimum=1)
    iterations_per_phase = validate_integer(iterations_per_phase, "iterations_per_phase", minimum=0)
    samples_per_iteration = validate_integer(
        samples_per_iteration, "samples_per_iteration", minimum=1
    )
    if seed_max_evaluations is not None:
        seed_max_evaluations = validate_integer(
            seed_max_evaluations, "seed_max_evaluations", minimum=1
        )
    include_intercept = _flag(include_intercept, "include_intercept")
    use_xray = _flag(use_xray, "use_xray")
    show_figures = _flag(show_figures, "show_figures")
    keep_figures = _flag(keep_figures, "keep_figures")
    if isinstance(quantity_columns, (str, bytes)) or not isinstance(quantity_columns, Sequence):
        raise TypeError("quantity_columns must be a sequence of nonnegative integers")
    columns = tuple(
        validate_integer(column, "quantity_columns", minimum=0) for column in quantity_columns
    )
    if len(set(columns)) != len(columns):
        raise ValueError("quantity_columns must hold unique nonnegative integers")
    data_path, xray_path = Path(data_file), Path(xray_file)
    if data_path.name.casefold() == xray_path.name.casefold():
        raise ValueError(
            "data_file and xray_file must have different file names, because both are copied "
            "into the run folder"
        )
    # Step 1: the data and the problem. The X-Ray workbook binds no model yet.
    data = read_workbook_model_data(data_path, quantity_columns=columns, has_header=True)
    domain, _ = parse_xray_workbook(xray_path)
    variable_names = tuple(variable.name for variable in domain.variables)
    quantity_names = tuple(quantity.name for quantity in domain.quantities_of_interest)
    if data.design_variable_names != variable_names or data.measure_names != quantity_names:
        raise ValueError(
            "the X-Ray workbook must declare the data columns in data order: design variables "
            f"{data.design_variable_names} and quantities of interest {data.measure_names}"
        )
    # The fit uses the complete rows only: one nonfinite value leaves a row undefined.
    row_count = data.design_samples.shape[0]
    retained = np.zeros(row_count, dtype=bool)
    retained[data.complete_rows] = True
    retained_count = int(np.count_nonzero(retained))
    partition: int | tuple[int, ...]
    # The results file records the fold setting as given: a count, or one label per data row.
    folds_setting: int | list[int]
    if isinstance(cross_validation_folds, (int, np.integer)) and not isinstance(
        cross_validation_folds, (bool, np.bool_)
    ):
        partition = validate_integer(cross_validation_folds, "cross_validation_folds", minimum=2)
        folds_setting = partition
        if partition > retained_count:
            raise ValueError(
                f"cross_validation_folds must be at most the {retained_count} complete data rows"
            )
    elif isinstance(cross_validation_folds, Sequence) and not isinstance(
        cross_validation_folds, (str, bytes)
    ):
        labels = [
            validate_integer(label, "cross_validation_folds", minimum=1)
            for label in cross_validation_folds
        ]
        if len(labels) != row_count:
            raise ValueError(
                f"cross_validation_folds must hold one fold label per data row ({row_count})"
            )
        folds_setting = labels
        partition = tuple(label for label, keep in zip(labels, retained, strict=True) if keep)
        if len(set(partition)) < 2:
            raise ValueError("the complete data rows must hold at least two fold labels")
    else:
        raise TypeError("cross_validation_folds must be an integer or a sequence of integers")
    designs = data.design_samples[retained]
    measures = data.measure_samples[retained]
    generator = np.random.default_rng(rng)
    # Requirements of the active quantities; an inactive quantity constrains nothing.
    quantities = domain.quantities_of_interest
    lower = np.array([q.lower if q.active else -np.inf for q in quantities])
    upper = np.array([q.upper if q.active else np.inf for q in quantities])

    figures: list[Figure] = []
    controller: XRayController | None = None
    session: XRaySession | None = None
    saved_directory: Path | None = None
    optimum: MappedOptimizationResult | None = None
    seed_is_good: bool | None = None
    solution_space: BoxOptimizationResult | None = None
    validation: SolutionSpacePurityEstimate | None = None
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("data_to_model_to_solution_space", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
                assert archive.path is not None
                shutil.copy2(data_path, archive.path / data_path.name)
                shutil.copy2(xray_path, archive.path / xray_path.name)
            print(
                f"Data: {row_count} samples, {len(variable_names)} design variables, "
                f"{len(quantity_names)} quantities of interest "
                f"({', '.join(variable_names)} -> {', '.join(quantity_names)}).",
                flush=True,
            )
            if retained_count < row_count:
                print(
                    f"Excluded data rows with a NaN or infinite value: "
                    f"{np.flatnonzero(~retained).tolist()}.",
                    flush=True,
                )
            space = domain.design_space
            requirements = ", ".join(
                f"{q.lower:g} <= {q.name} <= {q.upper:g}" for q in quantities if q.active
            )
            print(
                "Problem: design space "
                + " x ".join(
                    f"[{a:g}, {b:g}]" for a, b in zip(space.lower, space.upper, strict=True)
                )
                + f"; requirements {requirements or 'none'}.",
                flush=True,
            )

            # Step 2: cross-validated affine fit, then the refit on all complete rows.
            cross_validation = cross_validate(
                functools.partial(LinearSurrogate, include_intercept=include_intercept),
                designs,
                measures,
                data_validation_partition=partition,
                rng=generator,
            )
            model = cross_validation.model
            if not isinstance(model, LinearSurrogate):
                raise RuntimeError("cross-validation returned no refitted linear model")
            fold_count = len(cross_validation.fold_metrics)
            print(
                f"Cross-validation, {fold_count} folds: held-out R-squared "
                f"{_format_numbers(cross_validation.metrics.r_squared)}; "
                f"RMSE {_format_numbers(cross_validation.metrics.rmse)}.",
                flush=True,
            )

            # Step 3: the fitted model as a system. Its predictions are the measures.
            mapping = SurrogateMapping(performance_model=model)
            domain.configure(evaluator=mapping)
            evaluator = MappingEvaluator(mapping, performance_lower=lower, performance_upper=upper)

            # Step 4: the records, and a check that the model record rebuilds the predictions.
            model_record = LinearModelRecord.from_model(model, data, retained)
            problem_record = XRayProblemRecord.from_domain(domain)
            difference = float(
                np.max(np.abs(model_record.predict(designs) - model.predict(designs).mean))
            )
            print(
                f"Model record reproduces the model predictions (largest difference "
                f"{difference:.3g}).",
                flush=True,
            )

            if use_xray:
                # Step 5: the X-Ray projections of the fitted model.
                session = XRaySession(domain)
                if archive is None and not show_figures and not keep_figures:
                    # Nothing is saved, shown, or kept, so the session evaluates without a
                    # window. The child generator follows the controller order, so every
                    # output choice gives the same samples.
                    session.evaluate_projections(rng=_child_generator(generator))
                else:
                    from designoptpy.xray import create_xray_gui

                    controller = create_xray_gui(domain, session, show=False, rng=generator)
                    # A controller keeps model errors for its window; a script must stop on them.
                    if controller.last_error is not None:
                        raise controller.last_error
                    if archive is not None:
                        assert archive.path is not None
                        saved_directory = controller.save(archive.path)
                samples_per_projection = domain.number_samples_per_plot or 3_000
                print(
                    f"X-Ray: {len(session.projections)} projections of the fitted model, "
                    f"{samples_per_projection} samples per projection.",
                    flush=True,
                )
                if saved_directory is not None:
                    print(f"X-Ray export: {saved_directory}", flush=True)
            else:
                # Step 6: seed search from the design-space midpoint, inside every interval.
                optimum = optimize_performance_score(
                    evaluator,
                    0.5 * (space.lower + space.upper),
                    space.lower,
                    space.upper,
                    evaluation_budget=(
                        None
                        if seed_max_evaluations is None
                        else EvaluationBudget(total=seed_max_evaluations)
                    ),
                )
                seed = np.array(optimum.design, dtype=np.float64)
                if not np.all(np.isfinite(seed)):
                    raise RuntimeError(
                        "the seed search returned no design; increase seed_max_evaluations"
                    )
                seed_is_good = bool(
                    np.all(evaluator.evaluate(seed[None, :]).performance_deficit <= 0)
                )
                print(
                    f"Seed design {_format_numbers(seed)}, score {optimum.objective:.4g} "
                    f"(solver status {optimum.optimization.status.value}, "
                    f"{'good' if seed_is_good else 'bad'} design, "
                    f"{optimum.number_of_evaluations} model rows).",
                    flush=True,
                )
                # Box SSO from the zero-volume box at the seed.
                solution_space = optimize_box(
                    evaluator,
                    Box(seed, seed),
                    space,
                    options=BoxSsoOptions(
                        number_samples=samples_per_iteration,
                        maximum_exploration_iterations=iterations_per_phase,
                        maximum_consolidation_iterations=iterations_per_phase,
                    ),
                    rng=generator,
                )
                box = solution_space.candidate_box
                volume = float(np.prod(box.upper - box.lower))
                space_volume = float(np.prod(space.upper - space.lower))
                intervals = ", ".join(
                    f"{name} in [{a:.4g}, {b:.4g}]"
                    for name, a, b in zip(variable_names, box.lower, box.upper, strict=True)
                )
                print(
                    f"Solution box: {intervals}; volume {volume:.4g} of design-space volume "
                    f"{space_volume:.4g} ({100 * volume / space_volume:.2f} percent); "
                    f"termination {solution_space.termination_reason.value}.",
                    flush=True,
                )
                # Reference check: only the packaged data follow the known reference relation.
                packaged = (
                    data_path.resolve() == DATA_FILE.resolve()
                    and data.design_variable_names == ("x1", "x2", "x3")
                    and data.measure_names == ("y1", "y2")
                )
                if packaged:
                    validation = estimate_solution_space_purity(
                        MappingEvaluator(
                            reference_relation, performance_lower=lower, performance_upper=upper
                        ),
                        box,
                        box,
                        validation_samples,
                        rng=generator,
                    )
                if validation is None or validation.empirical_purity is None:
                    print(
                        "Reference check: skipped, because no reference relation is known for "
                        "this data file."
                        if not packaged
                        else "Reference check: unavailable, because no design entered the box.",
                        flush=True,
                    )
                else:
                    interval = validation.purity_interval
                    assert interval is not None
                    print(
                        f"Reference check: {validation.accepted_count} of "
                        f"{validation.in_region_count} new uniform designs in the box are good "
                        f"for the reference relation (purity {validation.empirical_purity:.4f}, "
                        f"95 percent Wilson interval [{interval[0]:.4f}, {interval[1]:.4f}]).",
                        flush=True,
                    )

            # Step 7: the records of a saved run.
            if archive is not None:
                assert archive.path is not None
                for name, record in (
                    (MODEL_RECORD_FILE, model_record.to_json()),
                    (PROBLEM_RECORD_FILE, problem_record.to_json()),
                ):
                    path = archive.path / name
                    path.write_text(
                        json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8"
                    )
                    print(f"Record: {path}", flush=True)

            # The figures are drawn only when they are saved, shown, or kept.
            if archive is not None or show_figures or keep_figures:
                # Matplotlib and the plotting views load only when a figure is drawn.
                import matplotlib.pyplot as plt

                from designoptpy.core.plotting.figures import save_figure
                from designoptpy.core.plotting.style import figure_style
                from designoptpy.sso.plotting import plot_selective_projection
                from designoptpy.surrogate.plotting import (
                    plot_cross_validation_predictions,
                    plot_data_scatter_full,
                    plot_surrogate_sections,
                )

                with plt.ioff(), plt.rc_context(figure_style()):
                    try:
                        drawn: list[tuple[str, Figure]] = []
                        # Each unordered pair of the five data columns once.
                        figure = plot_data_scatter_full(
                            data.design_samples,
                            data.measure_samples,
                            design_variable_names=data.design_variable_names,
                            measure_names=data.measure_names,
                        )
                        figures.append(figure)
                        drawn.append(("data_scatter", figure))
                        # One panel per measure and fold, titled with the fold R-squared.
                        figure = plot_cross_validation_predictions(
                            cross_validation, measure_names=data.measure_names, panels="per-fold"
                        )
                        figures.append(figure)
                        drawn.append(("cross_validation_predictions", figure))
                        # One-variable sections through the training-data mean.
                        figure = plot_surrogate_sections(
                            model,
                            design_variable_names=data.design_variable_names,
                            measure_names=data.measure_names,
                        )
                        figures.append(figure)
                        drawn.append(("model_sections", figure))
                        if solution_space is not None:
                            # The workbook pairs around the box, sampled with the fitted model.
                            projection = plot_selective_projection(
                                evaluator,
                                solution_space.candidate_box,
                                space,
                                desired_pairs=domain.desired_pairs,
                                number_samples=domain.number_samples_per_plot or 3_000,
                                columns=domain.maximum_number_of_plots_per_row,
                                axes_labels=[
                                    variable.display_name or variable.name
                                    for variable in domain.variables
                                ],
                                projection_options={
                                    "requirement_colors": [q.violation_color for q in quantities],
                                    "requirement_labels": [q.violation_text for q in quantities],
                                    "valid_options": {"label": "good design"},
                                },
                                rng=generator,
                            )
                            figures.append(projection.figure)
                            drawn.append(("solution_box_projections", projection.figure))
                        if archive is not None:
                            assert archive.path is not None
                            for stem, created in drawn:
                                save_figure(created, archive.path / f"{stem}.png")
                    except BaseException:
                        # A figure that fails to draw or save does not stay open.
                        for created in figures:
                            plt.close(created)
                        raise
            elapsed_seconds = time.perf_counter() - started
            print(f"Elapsed time: {elapsed_seconds:.1f} s.", flush=True)
            # The results file is the last result file of a saved run. The two records and the
            # X-Ray export keep the model, the problem, and the samples; the file names them.
            if archive is not None and archive.path is not None:
                results_path = write_run_results(
                    archive.path,
                    run_name="data_to_model_to_solution_space",
                    elapsed_seconds=elapsed_seconds,
                    settings={
                        "data_file": data_path.name,
                        "xray_file": xray_path.name,
                        "quantity_columns": list(columns),
                        "include_intercept": include_intercept,
                        "cross_validation_folds": folds_setting,
                        "use_xray": use_xray,
                        "iterations_per_phase": iterations_per_phase,
                        "samples_per_iteration": samples_per_iteration,
                        "seed_max_evaluations": seed_max_evaluations,
                        "validation_samples": validation_samples,
                        # A Generator or fresh entropy has no seed to record.
                        "seed": (
                            int(rng)
                            if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool)
                            else None
                        ),
                    },
                    results={
                        "data_rows": row_count,
                        "retained_rows": retained_count,
                        "design_variable_names": list(data.design_variable_names),
                        "measure_names": list(data.measure_names),
                        "r_squared": cross_validation.metrics.r_squared.tolist(),
                        "rmse": cross_validation.metrics.rmse.tolist(),
                        "record_prediction_difference": difference,
                        "model_record_file": MODEL_RECORD_FILE,
                        "problem_record_file": PROBLEM_RECORD_FILE,
                        "xray": (
                            None
                            if session is None
                            else {
                                "projections": len(session.projections),
                                "samples_per_projection": domain.number_samples_per_plot or 3_000,
                                "xray_export": (
                                    None if saved_directory is None else saved_directory.name
                                ),
                            }
                        ),
                        "seed_search": (
                            None
                            if optimum is None
                            else {
                                "design": np.asarray(optimum.design, dtype=np.float64).tolist(),
                                "score": float(optimum.objective),
                                "status": optimum.optimization.status.value,
                                "good": seed_is_good,
                                "model_rows": optimum.number_of_evaluations,
                            }
                        ),
                        "solution_box": (
                            None
                            if solution_space is None
                            else {
                                "lower": solution_space.candidate_box.lower.tolist(),
                                "upper": solution_space.candidate_box.upper.tolist(),
                            }
                        ),
                        "box_volume": (
                            None
                            if solution_space is None
                            else float(
                                np.prod(
                                    solution_space.candidate_box.upper
                                    - solution_space.candidate_box.lower
                                )
                            )
                        ),
                        "design_space_volume": float(np.prod(space.upper - space.lower)),
                        "termination_reason": (
                            None
                            if solution_space is None
                            else solution_space.termination_reason.value
                        ),
                        "reference_check": (
                            None
                            if validation is None
                            else {
                                "draw_count": validation.draw_count,
                                "accepted_count": validation.accepted_count,
                                "empirical_purity": validation.empirical_purity,
                                "purity_interval": (
                                    None
                                    if validation.purity_interval is None
                                    else list(validation.purity_interval)
                                ),
                            }
                        ),
                    },
                )
                print(f"Results: {results_path}", flush=True)
    except BaseException:
        # A failed run releases its window, so no hidden window outlives the error.
        if controller is not None:
            controller.close()
        raise

    # The run folder is closed: the figures first, then the X-Ray window.
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for created in figures:
                plt.close(created)
    if controller is not None:
        if show_figures:
            controller.show(block=not keep_figures)
        if not keep_figures:
            controller.close()
            controller = None
    return DataToSolutionSpaceResult(
        data=data,
        cross_validation=cross_validation,
        model_record=model_record,
        problem_record=problem_record,
        domain=domain,
        optimum=optimum,
        solution_space=solution_space,
        validation=validation,
        session=session,
        controller=controller,
        saved_directory=saved_directory,
        elapsed_seconds=elapsed_seconds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Fit a model to the packaged workbook data, search a solution box, record the run "
            "below RESULTS in the current folder, and show its figures."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder, record, or figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure windows")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display the INFO records,
    # for example one per SSO iteration, while the run works.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
