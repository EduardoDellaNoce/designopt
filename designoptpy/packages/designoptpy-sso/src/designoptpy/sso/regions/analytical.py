# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Analytical candidate region for tests and demonstrations.

An analytical region takes its membership from a caller-supplied score function. A point is
inside when its score is at most zero. ``-inf`` and ``+inf`` are definite scores: inside and
outside. An optional box check intersects this set with the sampling box.

Without the box check, the score alone decides membership, also outside the declared bounds.
The bounds then guide sampling proposals only, and the region has no membership box (see
:class:`~designoptpy.sso.regions.base.RegionQuery`). A product-family search still requires a
shared design inside the declared bounds of every member, because a product's solution space
lies inside its declared design space.

The region has no update or expansion rule, so component solution space optimization (SSO)
cannot use it. It supports membership queries, sampling, plotting, and product-family tests.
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
    """Candidate region defined by a score function, for tests and demonstrations only.

    Construction does not sample the score function, so it does not check that the region is
    nonempty.

    Parameters
    ----------
    bounds : Box
        Declared design domain, with positive width in every coordinate.
    score_function : AnalyticalScoreFunction | None, default=None
        Called as ``score_function(points, *score_parameters)`` with a point matrix of one
        sample per row. It returns one real score per row, without NaN. None makes every
        point inside before the box check.
    score_parameters : tuple[object, ...], default=()
        Positional arguments passed after the point matrix.
    sampling_bounds : Box | None, default=None
        Proposal box. Construction clips it to ``bounds``. None selects ``bounds``.
    definition : RegionDefinition | None, default=None
        Retained evidence for generic candidate-region consumers. It does not change
        membership.
    consider_sampling_box : bool, default=True
        True intersects the score set with :attr:`sampling_box`. False lets the score alone
        decide membership.

    Raises
    ------
    ValueError
        ``bounds`` has a zero-width coordinate, ``definition`` or ``sampling_bounds`` has
        another dimension, or ``sampling_bounds`` does not overlap ``bounds``.
    TypeError
        ``consider_sampling_box`` is not a Boolean.
    """

    bounds: Box
    score_function: AnalyticalScoreFunction | None = None
    score_parameters: tuple[object, ...] = ()
    sampling_bounds: Box | None = None
    definition: RegionDefinition | None = None
    consider_sampling_box: bool = True

    def __post_init__(self) -> None:
        """Validate the fields and clip ``sampling_bounds`` to ``bounds``."""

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
        """Proposal box: the clipped ``sampling_bounds``, or ``bounds`` when it is None."""

        return self.bounds if self.sampling_bounds is None else self.sampling_bounds

    @property
    def membership_box(self) -> Box | None:
        """Box outside which :meth:`classify` accepts no point, or None.

        Returns
        -------
        Box | None
            :attr:`sampling_box` when ``consider_sampling_box`` is true. None otherwise: the
            score alone decides membership, so the region can accept points outside every
            box, also outside ``bounds``.
        """
        return self.sampling_box if self.consider_sampling_box else None

    @property
    def plot_envelope(self) -> Box:
        """Plotting box: :attr:`sampling_box` with the box check, otherwise ``bounds``.

        Notes
        -----
        Retained ``definition`` evidence never changes the envelope. The evidence does not
        determine the analytical geometry, so an evidence box could cut the drawn region short.
        """
        return self.sampling_box if self.consider_sampling_box else self.bounds

    @property
    def measure(self) -> None:
        """None: an analytical region computes no geometric measure."""

        return None

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Classify sample rows with the score function and the optional box check.

        Parameters
        ----------
        samples : array_like
            Finite point matrix with one sample per row and one column per design variable.

        Returns
        -------
        RegionClassification
            Inclusive membership and one score per row. With the box check, the score is the
            larger of the analytical score and the box score. Without a score function, it is
            the box score. Without both, every row is inside with the score ``-inf``: no bound can
            be violated.

        Raises
        ------
        ValueError
            ``score_function`` returns a result that is not real and numeric, such as a
            complex or text array, a NaN score, or not one score per row.

        Notes
        -----
        A NaN score means that the score function did not evaluate its requirement. A label
        outside would turn a failed evaluation into a membership claim, so the region raises
        an error instead.
        """

        points = _points(samples, self.bounds.dimension)
        if self.score_function is None:
            # No function means no constraint, so no bound can be violated. The box score
            # replaces -inf below when the box check is on.
            score = np.full(points.shape[0], -np.inf)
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
        """Raise NotImplementedError: an analytical region has no update rule.

        Raises
        ------
        NotImplementedError
            Always.
        """

        del design_samples, is_inside, update_data

        raise NotImplementedError(
            "AnalyticalRegion does not support updates and cannot be used for component SSO"
        )

    def expanded(self, growth_rate: float) -> AnalyticalRegion:
        """Raise NotImplementedError: an analytical region has no expansion rule.

        Raises
        ------
        NotImplementedError
            Always.
        """

        del growth_rate

        raise NotImplementedError(
            "AnalyticalRegion does not support expansion and cannot be used for component SSO"
        )
