# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Recover the coefficients of a known affine and a known quadratic polynomial from probes.

Problem: two callbacks evaluate known polynomials of four variables. The lesson recovers
their coefficients from callback values at a few probe designs, checks them against the
known values, and compares the quadratic model with the standard quadratic program form.

Assumptions: the affine polynomial is ``f(x) = -x1 + 2 x2 - 3 x3 + 4 x4 - 5``. The quadratic
polynomial is ``g(x) = x1^2 + 2 x2^2 + 3 x3^2 + 4 x4^2 + 5 x1 x2 + 6 x1 x3 + 7 x1 x4 +
8 x2 x3 + 9 x2 x4 + 10 x3 x4 + 11 x1 + 12 x2 + 13 x3 + 14 x4 + 15``. The default probes are
centered at the origin with unit steps.

A call of :func:`run`, and also direct execution, prints both recovered models, the probe
row counts, the probe center and steps, and, when SymPy is installed, the symbolic Hessian
of the quadratic program form with the check ``H == 2 Q``. It records this console output in
a new ``RESULTS/coefficient_extraction/<timestamp>`` folder below the current folder and
writes the recovered coefficients there as ``coefficients.json``. The lesson draws no
figure. ``results_folder=None``, or the script option ``--no-save``, writes no file.

Theory: an affine function is fixed by its value at one center and its change along one step
per coordinate, so ``n + 1`` probes recover it. A quadratic function also needs the second
differences: one extra probe per coordinate and one per coordinate pair, so
``(n + 1) (n + 2) / 2`` probes (15 for four variables) recover it. For polynomials of degree
at most two, the recovery is exact up to rounding. The quadratic model is
``x^T Q x + linear . x + constant`` without a one-half factor: ``Q`` is symmetric, ``Q_ii``
is the coefficient of ``x_i^2``, and ``Q_ij = Q_ji`` is half the coefficient of
``x_i x_j``. The standard quadratic program form ``(1/2) x^T H x + F x + e`` has the one-half
factor, so its Hessian is ``H = 2 Q``. Symbolic differentiation finds a constant Hessian for
every design, which proves the quadratic form. Numeric probes only interpolate the callback
at finitely many designs, so they cannot prove the degree.
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
from designoptpy.point.coefficients import (
    AffineCoefficients,
    CoefficientProbeOptions,
    ProgramCoefficients,
    QuadraticCoefficients,
    extract_affine_coefficients,
    extract_program_coefficients_symbolic,
    extract_quadratic_coefficients,
)

NUMBER_VARIABLES: Final = 4
"""Number of design variables of both polynomials."""

ARCHIVE_DESCRIPTION: Final = "Coefficients recovered from two known four-variable polynomials."
"""Value of the ``description`` key of ``coefficients.json``."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RecoveredExampleCoefficients(ImmutableArrayRecord):
    """Recovered models of both polynomials, the symbolic program form, and the archive path.

    Attributes
    ----------
    affine : AffineCoefficients
        Affine model of :func:`affine_example`, with its probe evidence and geometry.
    quadratic : QuadraticCoefficients
        Quadratic model of :func:`quadratic_example`, with its probe evidence and geometry.
    symbolic : ProgramCoefficients or None
        Quadratic program form of :func:`quadratic_example` from symbolic differentiation;
        None when ``compare_symbolic`` is False.
    archive_path : pathlib.Path or None
        Path of ``coefficients.json`` in the run folder; None without a run folder.
    """

    affine: AffineCoefficients
    quadratic: QuadraticCoefficients
    symbolic: ProgramCoefficients | None
    archive_path: Path | None


def affine_example(designs: FloatArray) -> FloatArray:
    """Evaluate ``f(x) = -x1 + 2 x2 - 3 x3 + 4 x4 - 5`` for each design row.

    Parameters
    ----------
    designs : numpy.ndarray of shape (n_samples, 4)
        Finite design rows.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        One function value per row.
    """
    return -designs[:, 0] + 2.0 * designs[:, 1] - 3.0 * designs[:, 2] + 4.0 * designs[:, 3] - 5.0


def quadratic_example(
    designs: NDArray[np.float64] | NDArray[np.object_],
) -> NDArray[np.float64] | NDArray[np.object_]:
    """Evaluate the known quadratic polynomial ``g(x)`` for each design row.

    The function uses only arithmetic and indexing, so it also accepts the ``(1, 4)`` object
    array of SymPy symbols of the symbolic extractor and then returns one expression.

    Parameters
    ----------
    designs : numpy.ndarray of shape (n_samples, 4)
        Finite float64 design rows, or an object array of real SymPy symbols.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        One value per row, float64 for numeric rows and a SymPy expression for symbolic rows:
        ``x1^2 + 2 x2^2 + 3 x3^2 + 4 x4^2 + 5 x1 x2 + 6 x1 x3 + 7 x1 x4 + 8 x2 x3 + 9 x2 x4 +
        10 x3 x4 + 11 x1 + 12 x2 + 13 x3 + 14 x4 + 15``.
    """
    x1, x2, x3, x4 = (designs[:, index] for index in range(NUMBER_VARIABLES))
    squares = x1**2 + 2 * x2**2 + 3 * x3**2 + 4 * x4**2
    products = 5 * x1 * x2 + 6 * x1 * x3 + 7 * x1 * x4 + 8 * x2 * x3 + 9 * x2 * x4 + 10 * x3 * x4
    return squares + products + 11 * x1 + 12 * x2 + 13 * x3 + 14 * x4 + 15


def run(
    *,
    probe_options: CoefficientProbeOptions | None = None,
    compare_symbolic: bool = True,
    results_folder: str | Path | None = "RESULTS",
) -> RecoveredExampleCoefficients:
    """Recover both polynomials from probes, print the models, and archive them.

    Parameters
    ----------
    probe_options : CoefficientProbeOptions or None, default=None
        Probe settings passed unchanged to both extractors, for example bounds, a center and
        scale, a row cap, or ``retain_probes=False``. None uses the default probes: center at
        the origin, unit steps, and retained probe evidence.
    compare_symbolic : bool, default=True
        Also recover the quadratic program form of :func:`quadratic_example` by symbolic
        differentiation. This needs SymPy, the optional ``designoptpy-point[symbolic]``
        extra.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/coefficient_extraction/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and
        ``coefficients.json`` (see Notes). None writes no file.

    Returns
    -------
    RecoveredExampleCoefficients
        Both recovered models, the symbolic program form or None, and the archive path.

    Raises
    ------
    TypeError
        If ``probe_options`` is not a CoefficientProbeOptions record or None, or
        ``compare_symbolic`` is not a Boolean. These checks run before the run folder is
        created.
    ValueError
        If an extractor rejects the probe options, for example a row cap below the probe
        count.
    ImportError
        If ``compare_symbolic`` is True and SymPy is not installed. The message names
        ``designoptpy-point[symbolic]``.

    Notes
    -----
    ``coefficients.json`` holds one JSON object with the keys ``description``, ``affine``
    (``linear``, ``constant``, ``probe_rows``), ``quadratic`` (``quadratic``, ``linear``,
    ``constant``, ``probe_rows``), and ``symbolic`` (``hessian``, ``linear``, ``constant``).
    Every array is a nested list in the shape of the record field. ``symbolic`` is null
    without a symbolic result, and ``probe_rows`` is null when the probe evidence is not
    retained. The file has no NaN or infinity.

    With the default probes, the affine model uses 5 probe rows and the quadratic model 15.
    The expected values are ``linear = [[-1, 2, -3, 4]]`` and ``constant = [-5]`` for the
    affine polynomial; ``Q = [[1, 2.5, 3, 3.5], [2.5, 2, 4, 4.5], [3, 4, 3, 5],
    [3.5, 4.5, 5, 4]]``, ``linear = [[11, 12, 13, 14]]``, and ``constant = [15]`` for the
    quadratic polynomial.
    """
    if probe_options is not None and not isinstance(probe_options, CoefficientProbeOptions):
        raise TypeError(
            "probe_options must be CoefficientProbeOptions or None; "
            f"received {type(probe_options).__name__}"
        )
    if not isinstance(compare_symbolic, bool):
        raise TypeError(
            f"compare_symbolic must be bool; received {type(compare_symbolic).__name__}"
        )
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("coefficient_extraction", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        affine = extract_affine_coefficients(
            affine_example, NUMBER_VARIABLES, probe_options=probe_options
        )
        # One callback gives one model; a callback sequence would give a tuple.
        assert isinstance(affine, AffineCoefficients)
        print("Affine model f(x) = linear @ x + constant:", flush=True)
        print(f"  linear   {affine.linear.tolist()}", flush=True)
        print(f"  constant {affine.constant.tolist()}", flush=True)
        _print_probes(affine)
        quadratic = extract_quadratic_coefficients(
            quadratic_example, NUMBER_VARIABLES, probe_options=probe_options
        )
        assert isinstance(quadratic, QuadraticCoefficients)
        print("Quadratic model g(x) = x^T Q x + linear @ x + constant:", flush=True)
        print(f"  Q\n{quadratic.quadratic[0]}", flush=True)
        print(f"  linear   {quadratic.linear.tolist()}", flush=True)
        print(f"  constant {quadratic.constant.tolist()}", flush=True)
        _print_probes(quadratic)
        symbolic = None
        if compare_symbolic:
            symbolic = extract_program_coefficients_symbolic(
                quadratic_example, None, None, NUMBER_VARIABLES, programming="quadratic"
            )
            assert symbolic.quadratic is not None
            print("Symbolic quadratic program form g(x) = (1/2) x^T H x + F x + e:", flush=True)
            print(f"  H\n{symbolic.quadratic}", flush=True)
            print(f"  F {symbolic.linear.tolist()}, e {symbolic.constant!r}", flush=True)
            print(
                "  H == 2 Q: "
                f"{bool(np.array_equal(symbolic.quadratic, 2.0 * quadratic.quadratic[0]))}. "
                "The program form carries the factor 1/2, so its Hessian H is twice Q.",
                flush=True,
            )
            print(
                "  The constant symbolic Hessian proves the quadratic form; the probes only "
                "interpolate it.",
                flush=True,
            )
        archive_path = None
        if archive is not None:
            assert archive.path is not None
            archive_path = archive.path / "coefficients.json"
            archive_path.write_text(
                json.dumps(_archive_content(affine, quadratic, symbolic), indent=2, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            print(f"Coefficients saved to {archive_path}", flush=True)
    return RecoveredExampleCoefficients(
        affine=affine, quadratic=quadratic, symbolic=symbolic, archive_path=archive_path
    )


def _print_probes(model: AffineCoefficients) -> None:
    """Print the probe row count and the probe center and steps of one recovered model.

    Parameters
    ----------
    model : AffineCoefficients
        Recovered affine or quadratic model.

    Returns
    -------
    None
        The function prints two lines. Without retained evidence, the row count reads
        "not retained"; without geometry, the center and steps read "unavailable".
    """
    rows = _probe_rows(model)
    print(f"  probe rows {'not retained' if rows is None else rows}", flush=True)
    if model.geometry is None:
        print("  probe center and steps unavailable", flush=True)
    else:
        print(
            f"  probe center {model.geometry.center.tolist()}, "
            f"steps {model.geometry.scale.tolist()}",
            flush=True,
        )


def _probe_rows(model: AffineCoefficients) -> int | None:
    """Return the number of probe rows of a model, or None when no evidence is retained.

    Parameters
    ----------
    model : AffineCoefficients
        Recovered affine or quadratic model.

    Returns
    -------
    int or None
        Row count of the retained probe points; None when ``retain_probes`` was False.
    """
    return None if model.evaluation is None else int(model.evaluation.points.shape[0])


def _archive_content(
    affine: AffineCoefficients,
    quadratic: QuadraticCoefficients,
    symbolic: ProgramCoefficients | None,
) -> dict[str, object]:
    """Return the JSON object of ``coefficients.json``.

    Parameters
    ----------
    affine, quadratic : AffineCoefficients, QuadraticCoefficients
        Recovered models.
    symbolic : ProgramCoefficients or None
        Symbolic quadratic program form, or None.

    Returns
    -------
    dict
        The keys ``description``, ``affine``, ``quadratic``, and ``symbolic`` of the shared
        schema, with nested lists of floats. The probe bounds are left out, because absent
        bounds are infinite and strict JSON has no infinity.
    """
    symbolic_content = None
    if symbolic is not None and symbolic.quadratic is not None:
        symbolic_content = {
            "hessian": symbolic.quadratic.tolist(),
            "linear": symbolic.linear.tolist(),
            "constant": float(symbolic.constant),
        }
    return {
        "description": ARCHIVE_DESCRIPTION,
        "affine": {
            "linear": affine.linear.tolist(),
            "constant": affine.constant.tolist(),
            "probe_rows": _probe_rows(affine),
        },
        "quadratic": {
            "quadratic": quadratic.quadratic.tolist(),
            "linear": quadratic.linear.tolist(),
            "constant": quadratic.constant.tolist(),
            "probe_rows": _probe_rows(quadratic),
        },
        "symbolic": symbolic_content,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Recover the coefficients of two known polynomials and record the run below "
            "RESULTS in the current folder."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no coefficients.json"
    )
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS")
