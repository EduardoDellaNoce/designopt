# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Construct validated design and quantity records from complete editor rows.

The module keeps text conversion independent of widgets. It returns a new record only after
every field validates.
The controller decides when to install it, rebuild controls, and submit model work.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import cast

from designopt.sso.xray import DesignVariable, QuantityOfInterest


def _design_editor_record(current: DesignVariable, text: Mapping[str, str]) -> DesignVariable:
    """Build one complete design-variable proposal from numeric editor text.

    Parameters
    ----------
    current : DesignVariable
        Retained record whose name, unit, and description remain unchanged.
    text : Mapping[str, str]
        Fields space_lower, space_upper, box_lower, and box_upper.

    Returns
    -------
    DesignVariable
        New record with validated finite bounds, ordering, and solution-box containment.

    Raises
    ------
    KeyError
        If a required bound field is missing.
    ValueError
        If numeric text or the proposed bounds fail record validation.

    Notes
    -----
    Convert all bounds and construct one record. This permits a disjoint new interval without
    temporarily installing invalid intermediate bounds. Conversion or validation errors leave
    the retained record unchanged.
    """
    return replace(
        current,
        lower=float(text["space_lower"]),
        upper=float(text["space_upper"]),
        box_lower=float(text["box_lower"]),
        box_upper=float(text["box_upper"]),
    )


def _qoi_editor_record(
    current: QuantityOfInterest, text: Mapping[str, str], *, normalized: bool
) -> QuantityOfInterest:
    """Build one complete quantity-of-interest (QoI) proposal from editor text.

    Parameters
    ----------
    current : QuantityOfInterest
        Retained requirement record.
    text : Mapping[str, str]
        Fields lower, upper, and color. Color contains three comma-separated components.
    normalized : bool
        Whether the evaluator supplies normalized deficits instead of raw measures.

    Returns
    -------
    QuantityOfInterest
        New record with ordered non-NaN limits and valid red, green, and blue components.

    Raises
    ------
    KeyError
        If a required limit or color field is missing.
    ValueError
        If numeric text, limits, or color fail validation, or normalized measure limits change.

    Notes
    -----
    Record construction validates all fields together. A normalized-deficit evaluator already
    defines acceptance through zero deficit, so its raw-measure limits cannot change here.
    Its display color can change without model evaluation.
    """
    color = tuple(float(value.strip()) for value in text["color"].split(","))
    proposed = replace(
        current,
        lower=float(text["lower"]),
        upper=float(text["upper"]),
        violation_color=cast(tuple[float, float, float], color),
    )
    if normalized and (proposed.lower != current.lower or proposed.upper != current.upper):
        raise ValueError("measure limits are unavailable for normalized-deficit evaluators")
    return proposed
