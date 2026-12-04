# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Convert stored Box X-Ray observations to deficits and trim a box from them.

The stored-data mode in the :mod:`designoptpy.sso.xray` module docstring explains the conversion,
the valid rows, and the limits of a trimmed box.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.geometry import Box

from ._projection import ProjectionPairEvaluation, classify_projection_evaluation
from ._workflow_policy import _validate_trimming_work
from ._xray_domain import XRayDomain
from .box import BoxTrimmingControls, BoxTrimResult, box_measure_volume, trim_box, trimming_order
from .evaluation import MappingEvaluationMetadata, _deficit_conversion
from .models import BoxSsoOptions


@dataclass(frozen=True, slots=True, eq=False)
class XRayStoredBoxResult(ImmutableArrayRecord):
    """Box selected from stored design rows only, without a model call.

    Attributes
    ----------
    candidate_box : Box
        Selected box.
    initial_box : Box
        Extent of the valid rows inside the design space, where the search starts.
    number_stored_rows : int
        Number of stored rows.
    total_valid_rows : int
        Number of valid rows inside the design space.
    number_valid_rows, number_other_rows : int
        Numbers of valid and other rows inside ``candidate_box``.
    trimming_complete : bool or None
        Whether every requested trimming pass ran. ``None`` when an uncapped custom trimmer
        did not report it. A complete search does not prove validity between the rows.
    trimming_passes : int or None
        Number of completed trimming passes, or ``None`` when an uncapped custom trimmer did
        not report it. A pass cap can select a smaller box than a longer search.
    final_measure : float
        Geometric volume of ``candidate_box``, in the product of the design-variable units.
    selected_measure : float
        Configured measure of ``candidate_box``, as the trimmer reported it. Without a trim,
        the measure of ``initial_box`` with a usefulness fraction of one.
    options : BoxSsoOptions
        Effective options. Only the trimming order and orderer, the measure, the trimmer, the
        slack, the pass policy, the pass cap, and the performance scoring act on a stored
        search. The search calls the measure once on ``initial_box`` with a usefulness fraction
        of one. It calls the orderer and the trimmer only when ``initial_box`` holds a row that
        is not valid; otherwise ``candidate_box`` is ``initial_box``.
        :attr:`XRayDomain.optimization_options` gives the stored-search defaults.
    """

    candidate_box: Box
    initial_box: Box
    number_stored_rows: int
    total_valid_rows: int
    number_valid_rows: int
    number_other_rows: int
    trimming_complete: bool | None
    trimming_passes: int | None
    final_measure: float
    selected_measure: float
    options: BoxSsoOptions


def stored_evaluation(domain: XRayDomain) -> DesignEvaluation:
    """Convert the stored measures of a domain to deficits under its current limits.

    Parameters
    ----------
    domain : XRayDomain
        Domain with stored observations, quantity limits, and deficit conversion options.

    Returns
    -------
    DesignEvaluation
        Deficits and measures, with the columns in the current record order. A positive
        infinite measure stays a rejection.

    Raises
    ------
    ValueError
        If the domain has no stored source or its limits do not match the response widths.
    """
    if domain.sample_data is None:
        raise ValueError("stored evaluation requires sample_data")
    data = domain.sample_data.aligned(
        tuple(item.name for item in domain.variables),
        tuple(item.name for item in domain.quantities_of_interest),
    )
    performance = data.performance_measures
    physical = data.physical_measures
    if physical is None:
        physical = np.empty((data.number_rows, 0))
    performance_deficit, performance_factor = _deficit_conversion(
        np.asarray([item.lower for item in domain.quantities_of_interest]),
        np.asarray([item.upper for item in domain.quantities_of_interest]),
        domain.performance_deficit_options,
    ).convert(performance)
    physical_deficit, physical_factor = _deficit_conversion(
        domain.physical_lower, domain.physical_upper, domain.physical_deficit_options
    ).convert(physical)
    return DesignEvaluation(
        performance_deficit,
        physical_deficit,
        MappingEvaluationMetadata(performance, physical, None, performance_factor, physical_factor),
    )


def trim_stored_box(
    domain: XRayDomain, options: BoxSsoOptions, rng: np.random.Generator
) -> XRayStoredBoxResult:
    """Shrink the extent of the valid stored rows into a box (see :mod:`designoptpy.sso.xray`).

    Parameters
    ----------
    domain : XRayDomain
        Stored source and current limits. Only rows inside the design space set the initial
        box.
    options : BoxSsoOptions
        Effective options; see :attr:`XRayStoredBoxResult.options` for the fields that act and
        when the callbacks run.
    rng : numpy.random.Generator
        Generator passed to the trimming orderer. The built-in orderer draws from it only for
        a random order.

    Returns
    -------
    XRayStoredBoxResult
        Selected box with its row counts and trimming diagnostics.

    Raises
    ------
    ValueError
        If no stored row in the design space is valid, or a custom trimmer returns a box
        outside the initial box, an invalid measure, or invalid capped-work diagnostics.
    """
    if domain.sample_data is None:
        raise ValueError("stored trimming requires sample_data")
    data = domain.sample_data.aligned(
        tuple(item.name for item in domain.variables),
        tuple(item.name for item in domain.quantities_of_interest),
    )
    evaluation = stored_evaluation(domain)
    evidence: ProjectionPairEvaluation = classify_projection_evaluation(
        data.design_samples,
        evaluation,
        rng,
        performance_active=domain._active_mask(),
        performance_scoring=options.performance_scoring,
    )
    valid = evidence.is_good & evidence.is_feasible & ~evidence.model_rejected
    admitted_valid = valid & domain.design_space.contains(data.design_samples)
    if not np.any(admitted_valid):
        raise ValueError(
            "No stored row in the design space is valid under the current limits, "
            "so no box can be selected."
        )
    points = data.design_samples
    initial = Box(np.min(points[admitted_valid], axis=0), np.max(points[admitted_valid], axis=0))
    initial_rows = initial.contains(points)
    measure = options.measure or box_measure_volume
    selected_measure = float(measure(initial, 1.0))
    candidate = initial
    diagnostics = BoxTrimResult(initial, selected_measure, 0, True, 0)
    if np.any(~valid[initial_rows]):
        orderer = options.trimming_orderer or trimming_order
        order = orderer(
            ~valid[initial_rows],
            evidence.score[initial_rows],
            mode=options.trimming_order,
            rng=rng,
        )
        trimmer = options.trimmer or trim_box
        raw = trimmer(
            points[initial_rows],
            valid[initial_rows],
            order,
            initial,
            measure=measure,
            slack=options.trimming_slack,
            passes=options.trimming_passes,
            controls=BoxTrimmingControls(options.maximum_trimming_passes),
        )
        _validate_trimming_work(raw, options.maximum_trimming_passes)
        diagnostics = raw if isinstance(raw, BoxTrimResult) else BoxTrimResult(*raw)
        candidate, selected_measure = diagnostics.candidate_box, diagnostics.measure
    if (
        not isinstance(candidate, Box)
        or candidate.dimension != initial.dimension
        or np.any(candidate.lower < initial.lower)
        or np.any(candidate.upper > initial.upper)
    ):
        raise ValueError("stored trimmer candidate must be contained within the valid-row extent")
    if not np.isfinite(selected_measure) or selected_measure < 0:
        raise ValueError("stored trimmer measure must be finite and nonnegative")
    inside = candidate.contains(points)
    return XRayStoredBoxResult(
        candidate,
        initial,
        data.number_rows,
        int(np.count_nonzero(admitted_valid)),
        int(np.count_nonzero(inside & valid)),
        int(np.count_nonzero(inside & ~valid)),
        diagnostics.search_complete,
        diagnostics.passes_completed,
        box_measure_volume(candidate, 1.0),
        float(selected_measure),
        options,
    )
