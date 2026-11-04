# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Provide analytical candidate regions for tests and demonstrations.

A caller-supplied score function classifies each point. Nonpositive scores indicate inside points.
Optional proposal-box checks constrain membership. These controlled examples do not support geometry
updates or expansion.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.geometry import Box

from .base import (
    RegionClassification,
    RegionDefinition,
    _points,
    _strict_logical,
    _validate_region_fields,
)

type AnalyticalScoreFunction = Callable[..., object]


@dataclass(frozen=True, slots=True, eq=False)
class AnalyticalRegion(ImmutableArrayRecord):
    """Analytical candidate region for tests and demonstrations only.

    The score function receives a point matrix followed by ``score_parameters``.
    Each row is one sample. The score function returns one score per row. Nonpositive scores
    are inside. The optional sampling box also constrains membership when
    ``consider_sampling_box`` is true.
    If this option is false, the score alone determines membership, including outside ``bounds``.
    Declared bounds then guide proposals rather than imposing a membership condition, and the
    region has no membership box (see :class:`RegionQuery`). A product-family search still
    requires a shared design inside the declared bounds of every member, because a product's
    solution space lies inside its declared design space.

    This class cannot update or expand its geometry. Do not use it in component solution space
    optimization (SSO).
    Its :class:`CandidateRegion` interface supports query, sampling, plotting, and product-family
    controlled test examples.

    Parameters
    ----------
    bounds : Box
        Read-only outer design-space bounds.
    score_function : callable, optional
        Analytical function returning one score per sample row. An omitted
        function makes every point inside before optional box classification.
    score_parameters : tuple[object, ...]
        Positional arguments forwarded after the sample matrix.
    sampling_bounds : Box, optional
        Proposal and optional membership bounds. Values are clipped to
        ``bounds``; the full design space is used when omitted.
    definition : RegionDefinition, optional
        Retained sample, membership, and boundary evidence for generic
        candidate-region consumers.
    consider_sampling_box : bool
        Whether the clipped sampling box contributes to membership and score.
        False leaves both decisions entirely to the analytical score.
    """

    bounds: Box
    score_function: AnalyticalScoreFunction | None = None
    score_parameters: tuple[object, ...] = ()
    sampling_bounds: Box | None = None
    definition: RegionDefinition | None = None
    consider_sampling_box: bool = True

    def __post_init__(self) -> None:
        """Validate dimensions, options, and retained definition evidence.

        No call-time inputs.

        The method reads bounds, definition evidence, score parameters, and optional sampling
        bounds. It requires matching component dimensions and a Boolean sampling-box flag. It
        clips an overlapping sampling box to the domain and rejects a disjoint one. It stores
        score parameters and retained arrays independently. Membership remains the score
        callback contract; construction does not sample or prove the analytical region
        nonempty.

        Returns
        -------
        None
            No return value.
        """

        _validate_region_fields(self.bounds, self.definition)
        parameters = tuple(self.score_parameters)
        object.__setattr__(self, "score_parameters", parameters)
        object.__setattr__(
            self,
            "consider_sampling_box",
            _strict_logical(self.consider_sampling_box, "consider_sampling_box"),
        )
        if self.sampling_bounds is not None:
            if self.sampling_bounds.dimension != self.bounds.dimension:
                raise ValueError("sampling_bounds and bounds dimensions differ")
            lower = np.maximum(self.sampling_bounds.lower, self.bounds.lower)
            upper = np.minimum(self.sampling_bounds.upper, self.bounds.upper)
            if np.any(lower > upper):
                raise ValueError("sampling_bounds must overlap candidate-region bounds")
            object.__setattr__(self, "sampling_bounds", Box(lower, upper))
        ImmutableArrayRecord.__post_init__(self)

    @property
    def sampling_box(self) -> Box:
        """Return the clipped sampling bounds or the full design space.

        No call-time inputs.

        Returns
        -------
        Box
            Proposal bounds in design-variable order.
        """

        return self.bounds if self.sampling_bounds is None else self.sampling_bounds

    @property
    def membership_box(self) -> Box | None:
        """Return the box outside which :meth:`classify` accepts no point, if one exists.

        No call-time inputs.

        Returns
        -------
        Box | None
            :attr:`sampling_box` when ``consider_sampling_box`` is true, because classification
            then requires it. ``None`` otherwise: the score alone decides membership, so the
            region can accept points outside every box, also outside ``bounds``.
        """
        return self.sampling_box if self.consider_sampling_box else None

    @property
    def plot_envelope(self) -> Box:
        """Return the box that the candidate-space plotters cover with their grid.

        No call-time inputs.

        Returns
        -------
        Box
            :attr:`sampling_box` when ``consider_sampling_box`` is true, otherwise ``bounds``.
            Retained ``definition`` evidence never changes the envelope.

        Notes
        -----
        With the box check, membership requires :attr:`sampling_box`, which construction clips
        to ``bounds``. Without it, the score function alone decides membership, which can
        reach any point of the domain. Evidence does not determine the analytical geometry,
        so an evidence box could cut the drawn region short.
        """
        return self.sampling_box if self.consider_sampling_box else self.bounds

    @property
    def measure(self) -> None:
        """Return ``None`` because analytical test-region measure is unavailable.

        No call-time inputs.

        Returns
        -------
        None
            Analytical test regions do not compute a geometric measure.
        """

        return None

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Classify sample rows using the analytical and optional box scores.

        Parameters
        ----------
        samples : object
            Finite point matrix with one sample per row and one column per design variable.

        Returns
        -------
        RegionClassification
            Inclusive membership and one signed score per sample row.

        Raises
        ------
        ValueError
            ``score_function`` returns a result that is not real and numeric, such as a complex
            or text array. A score is NaN. The result is not one score per sample. Positive and
            negative infinity are valid scores.

        Notes
        -----
        Nonpositive scores define the analytical set. When enabled, box membership intersects that
        set with the clipped proposal envelope. This intersection keeps boundary rules visible.
        A NaN score means that the callback did not evaluate its requirement. Labeling that row
        outside would turn a failed evaluation into a membership claim, so the region raises
        instead. An infinite
        score is a definite signal: ``-inf`` is inside and ``+inf`` is outside.
        """

        points = _points(samples, self.bounds.dimension)
        if self.score_function is None:
            # No function means no score of its own. The box score replaces NaN below.
            score = np.full(points.shape[0], np.nan)
            inside = np.ones(points.shape[0], dtype=bool)
        else:
            raw = np.asarray(self.score_function(points, *self.score_parameters))
            # Check the type before the float conversion, which would drop an imaginary part.
            if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
                raise ValueError("score_function must return real scores without NaN")
            score = raw.astype(float).reshape(-1)
            if score.shape != (points.shape[0],):
                raise ValueError("score_function must return one score per sample")
            if np.any(np.isnan(score)):
                raise ValueError("score_function must return real scores without NaN")
            inside = score <= 0
        if self.consider_sampling_box:
            inside_box, score_box = self.sampling_box.classify(points)
            inside &= inside_box
            score = score_box if self.score_function is None else np.maximum(score, score_box)
        return RegionClassification(inside, score)

    def update_candidate_space(
        self,
        design_samples: ArrayLike,
        is_inside: object,
        update_data: object | None = None,
    ) -> AnalyticalRegion:
        """Report that analytical test regions do not define update behavior.

        Parameters
        ----------
        design_samples : object
            Sample rows that a production region would use for an update.
        is_inside : object
            Membership labels aligned with ``design_samples``.
        update_data : object, optional
            Representation-specific update data.

        Returns
        -------
        AnalyticalRegion
            Never returned because this operation is unsupported.

        Raises
        ------
        NotImplementedError
            Always, because analytical controlled test examples have no update rule.
        """

        del design_samples, is_inside, update_data

        raise NotImplementedError(
            "AnalyticalRegion does not support updates and cannot be used for component SSO"
        )

    def expanded(self, growth_rate: float) -> AnalyticalRegion:
        """Report that analytical test regions do not define expansion behavior.

        Parameters
        ----------
        growth_rate : float
            Growth request that a production region would apply.

        Returns
        -------
        AnalyticalRegion
            Never returned because this operation is unsupported.

        Raises
        ------
        NotImplementedError
            Always, because analytical controlled test examples have no expansion rule.
        """

        del growth_rate

        raise NotImplementedError(
            "AnalyticalRegion does not support expansion and cannot be used for component SSO"
        )
