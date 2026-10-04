"""Declare evaluator requirement widths without evaluating physical models.

A schema describes the column count and optional final prediction-validity role
of each response group. Unknown declarations remain ``None``. Known declarations
let composite evaluators preserve layouts when no high-fidelity row is selected.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import cast

from designopt.core import DesignEvaluation


@dataclass(frozen=True, slots=True)
class EvaluationSchema:
    """Declare response widths and zero-based final validity-column indices.

    Keep unknown widths as ``None``. Zero means a known absent response group.
    A validity role identifies the final column of a known nonempty group.
    Declarations describe output meanings independently of selected model rows.

    Parameters
    ----------
    performance_width, physical_width : int or None, optional
        Effective requirement counts, including any appended validity column.
    performance_validity_column, physical_validity_column : int or None, optional
        Zero-based index of an appended prediction-range requirement.

    Raises
    ------
    ValueError
        If widths are negative or roles do not identify known final columns.
    TypeError
        If widths or roles are not integers or ``None``. Boolean values are invalid.
    """

    performance_width: int | None = None
    physical_width: int | None = None
    performance_validity_column: int | None = None
    physical_validity_column: int | None = None

    def __post_init__(self) -> None:
        """Validate both response groups and normalize integer scalar types."""
        for name in (
            "performance_width",
            "physical_width",
            "performance_validity_column",
            "physical_validity_column",
        ):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, Integral):
                    raise TypeError(f"{name} must be an integer or None")
                if value < 0:
                    raise ValueError(f"{name} must be nonnegative")
                object.__setattr__(self, name, int(value))
        for name in ("performance", "physical"):
            width = getattr(self, f"{name}_width")
            role = getattr(self, f"{name}_validity_column")
            if role is not None and (width is None or width == 0 or role != width - 1):
                raise ValueError(f"{name} validity role must identify a known final column")


def evaluator_schema(evaluator: object, declaration: EvaluationSchema | None) -> EvaluationSchema:
    """Use an explicit declaration or an optional evaluator schema method.

    Parameters
    ----------
    evaluator : object
        Evaluator that may provide ``get_channel_schema()`` without model work.
    declaration : EvaluationSchema or None
        Explicit override for an opaque evaluator or callable.

    Returns
    -------
    EvaluationSchema
        Declared layout, or unknown widths when no declaration is available.

    Raises
    ------
    TypeError
        If an explicit or returned declaration has the wrong type.
    """
    if declaration is not None:
        if not isinstance(declaration, EvaluationSchema):
            raise TypeError("evaluator schema must be EvaluationSchema or None")
        return declaration
    getter = getattr(evaluator, "get_channel_schema", None)
    if getter is None:
        return EvaluationSchema()
    if not callable(getter):
        raise TypeError("get_channel_schema must be callable")
    result = getter()
    if not isinstance(result, EvaluationSchema):
        raise TypeError("get_channel_schema must return EvaluationSchema")
    return result


def combine_schemas(low: EvaluationSchema, high: EvaluationSchema) -> EvaluationSchema:
    """Reconcile declared raw requirement counts and appended validity roles.

    Return an unknown group when either raw width is unavailable. Otherwise,
    require equal raw widths and declare a validity column if either child has one.

    Parameters
    ----------
    low, high : EvaluationSchema
        Child layouts queried without model work.

    Returns
    -------
    EvaluationSchema
        Common effective layout after neutral validity padding.

    Raises
    ------
    ValueError
        If known child raw requirement widths differ.
    """
    widths: list[int | None] = []
    roles: list[int | None] = []
    for name in ("performance", "physical"):
        low_width = getattr(low, f"{name}_width")
        high_width = getattr(high, f"{name}_width")
        low_role = getattr(low, f"{name}_validity_column")
        high_role = getattr(high, f"{name}_validity_column")
        if low_width is None or high_width is None:
            widths.append(None)
            roles.append(None)
            continue
        raw_width = low_width - int(low_role is not None)
        if raw_width != high_width - int(high_role is not None):
            raise ValueError(f"high- and low-fidelity {name} schemas differ")
        tagged = low_role is not None or high_role is not None
        widths.append(raw_width + int(tagged))
        roles.append(raw_width if tagged else None)
    return EvaluationSchema(widths[0], widths[1], roles[0], roles[1])


def observed_schema(
    evaluation: DesignEvaluation, declaration: EvaluationSchema
) -> EvaluationSchema:
    """Validate observed widths and explicit metadata roles against known declarations.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Row-aligned child deficits and original child metadata.
    declaration : EvaluationSchema
        Known layout rules; unknown widths defer to the observed response.

    Returns
    -------
    EvaluationSchema
        Complete observed widths and effective validity roles.

    Raises
    ------
    ValueError
        If evaluated widths or explicit roles contradict known declarations.
    """
    widths = [
        evaluation.performance_deficit.shape[1],
        evaluation.physical_feasibility_deficit.shape[1],
    ]
    roles: list[int | None] = []
    missing = object()
    for name, width in zip(("performance", "physical"), widths, strict=True):
        field = f"{name}_validity_column"
        metadata = evaluation.metadata
        role = (
            metadata.get(field, missing)
            if isinstance(metadata, Mapping)
            else getattr(metadata, field, missing)
        )
        if role is not missing:
            observed_role = cast(int | None, role)
            if name == "performance":
                EvaluationSchema(width, None, observed_role)
            else:
                EvaluationSchema(None, width, None, observed_role)
        declared_width = getattr(declaration, f"{name}_width")
        declared_role = getattr(declaration, field)
        if declared_width is not None:
            if width != declared_width:
                raise ValueError(f"{name} response width contradicts its declared schema")
            if role is not missing and role != declared_role:
                raise ValueError(f"{name} validity role contradicts its declared schema")
            role = declared_role
        roles.append(None if role is missing else cast(int | None, role))
    return EvaluationSchema(widths[0], widths[1], roles[0], roles[1])
