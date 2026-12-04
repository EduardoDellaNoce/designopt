# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Candidate region as an axis-aligned box fitted to labeled evidence.

A bounding-box region is the tight box of its inside evidence: on each axis, the interval from
the smallest to the largest inside coordinate. Membership is the inclusive test of this box.
The evidence is the labeled sample rows that the region retains (see
:class:`~designoptpy.sso.regions.base.RegionDefinition`).

An update merges new labeled rows into the evidence. A new row replaces an earlier row with the
same coordinates. When the new rows have both inside and outside labels, the box fitted to the
new inside rows also restricts the earlier evidence: an earlier inside row outside that box
becomes outside. The region then refits the box to the merged inside rows.

The relaxed evidence box moves each face of the tight box outward to the nearest outside row
whose other coordinates lie inside the tight box. A row elsewhere, such as one near a corner,
cannot set a face. Without such a row, the extremum of all rows sets the face. The domain clips
the result. The sampling box interpolates between the fitted box and the relaxed box, so
sampling can explore toward the excluded evidence without a change of membership.

Face-support rows are, for each face, the nearest row on each side of it among the rows whose
other coordinates lie inside the box. The evidence marks them as shape rows.

Trimming uses planar proposals (see :mod:`designoptpy.sso.regions.trimming`) only to select the
rows to remove. The box does not store the planes. It refits to the remaining inside rows, so its
membership can differ from the removal mask of the proposal: it can keep a masked row, such as
the target, that lies inside the box of the remaining inside rows, and it can remove earlier
evidence rows outside the mask.

Growth moves every face outward by a fraction of the domain width of its axis, inside the domain
(see :func:`~designoptpy.core.geometry.grow_box`).

Examples
--------
>>> from designoptpy.core.geometry import Box
>>> from designoptpy.sso.regions import BoundingBoxRegion
>>> samples = [[0.2, 0.3], [0.6, 0.5], [0.9, 0.9]]
>>> region = BoundingBoxRegion.fit(Box([0, 0], [1, 1]), samples, [True, True, False])
>>> region.box.lower.tolist(), region.box.upper.tolist()
([0.2, 0.3], [0.6, 0.5])
>>> region.contains([[0.4, 0.4], [0.9, 0.9]]).tolist()
[True, False]
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box, grow_box

from .base import (
    RegionClassification,
    RegionDefinition,
    TrimmingGeometryUnavailableError,
    _binary_labels,
    _definition_boxes,
    _merge_labeled_evidence,
    _points,
    _strict_logical,
    _validate_contained_box,
    _validate_region_fields,
)
from .planar import planar_trimming_candidates
from .trimming import PlanarTrimmingOptions


def _fitted_bounds(
    bounds: Box, points: FloatArray, labels: BoolArray
) -> tuple[FloatArray, FloatArray]:
    """Return the lower and upper bounds of the tight box of the inside rows.

    Parameters
    ----------
    bounds : Box
        Design domain of the region.
    points : FloatArray
        Finite sample matrix with one column per domain coordinate.
    labels : BoolArray
        Aligned inside labels.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Coordinate minima and maxima of the inside rows.

    Raises
    ------
    ValueError
        No row is inside, or an inside row lies outside ``bounds``.
    """
    if not np.any(labels):
        raise ValueError("at least one definition sample must be inside")
    # A sample matrix has few columns and many rows; NumPy reduces such a matrix faster column
    # by column than along its first axis. The extrema are the same.
    columns = [points[labels, dimension] for dimension in range(points.shape[1])]
    lower = np.array([np.min(column) for column in columns])
    upper = np.array([np.max(column) for column in columns])
    if np.any(lower == 0.0) or np.any(upper == 0.0):
        # The coordinates -0.0 and +0.0 tie, and the reduction order decides which sign an
        # extremum keeps. Repeat the matrix reduction of a full fit so that the sign agrees.
        selected = points[labels]
        lower, upper = np.min(selected, axis=0), np.max(selected, axis=0)
    # Every inside row lies in the domain exactly when the coordinate extrema do.
    if np.any(lower < bounds.lower) or np.any(upper > bounds.upper):
        raise ValueError("inside definition samples must lie inside candidate-region bounds")
    return np.maximum(lower, bounds.lower), np.minimum(upper, bounds.upper)


def _fitted_box(bounds: Box, points: FloatArray, labels: BoolArray) -> Box:
    """Return the tight box of the inside rows; :func:`_fitted_bounds` states the errors."""
    return Box(*_fitted_bounds(bounds, points, labels))


def _mixed_update(
    bounds: Box, points: FloatArray, labels: BoolArray
) -> tuple[FloatArray, FloatArray, BoolArray] | None:
    """Return the box of a mixed-label evidence update without merging the prior evidence.

    The full update merges the new rows into the prior evidence and refits the box. This
    function finds the refitted box from the new rows alone, or returns None when it cannot
    prove the result.

    Parameters
    ----------
    bounds : Box
        Design domain of the region.
    points : FloatArray
        Validated finite new rows with one column per domain coordinate.
    labels : BoolArray
        Aligned new inside labels.

    Returns
    -------
    tuple[FloatArray, FloatArray, BoolArray] | None
        Lower bounds, upper bounds, and the inclusive membership of each new row in the
        refitted box. None when the labels are not mixed or the proof fails; the caller then
        merges in full.

    Raises
    ------
    ValueError
        A new inside row lies outside ``bounds``, as in the full update.

    Notes
    -----
    Let F be the box fitted to the new inside rows. A mixed-label update keeps a prior inside
    row only when it lies in F, so the kept prior rows never reach beyond F. The merge gives
    each coordinate its last label. A new inside row therefore stays inside unless a later
    new row with the same coordinates is outside. Every face of F stays attained, and the
    refitted box equals F, when no outside row equals a new inside row that lies on a face
    of F. Such an outside row lies on a face of F itself, so only those rows need the
    comparison. The test compares coordinates with ``==`` and ignores the row order. It can
    only find more duplicates than the merge does, so a None result costs time but never
    changes a box.
    """
    if not (np.any(labels) and np.any(~labels)):
        return None
    lower, upper = _fitted_bounds(bounds, points, labels)
    # Inclusive box membership, column by column for the reason given in _fitted_bounds.
    within = np.ones(points.shape[0], dtype=bool)
    for dimension in range(points.shape[1]):
        column = points[:, dimension]
        within &= (column >= lower[dimension]) & (column <= upper[dimension])
    # Only an outside row inside F can repeat a face row; usually there is none.
    outside_within = within & ~labels
    if np.any(outside_within):
        on_face = within & np.any((points == lower) | (points == upper), axis=1)
        inside_on_face = points[on_face & labels]
        for row in points[on_face & outside_within]:
            if np.any(np.all(inside_on_face == row, axis=1)):
                return None
    return lower, upper, within


def _face_shape_rows(samples: FloatArray, box: Box) -> BoolArray:
    """Mark the face-support rows of ``box`` (see the module docstring).

    Parameters
    ----------
    samples : FloatArray
        Finite sample matrix with one column per box coordinate.
    box : Box
        Box whose faces need support rows.

    Returns
    -------
    BoolArray
        Row mask of the nearest row on each side of each face.

    Notes
    -----
    The test uses inclusive coordinate comparisons only. It computes no normalized violation
    score, so a far row cannot raise the score-range error of :meth:`Box.classify`. The first
    row at the smallest distance wins an exact tie, as in a stable distance sort. Membership
    labels do not take part in the selection.
    """

    shape = np.zeros(samples.shape[0], dtype=bool)
    within = (samples >= box.lower) & (samples <= box.upper)
    dimensions = np.arange(box.dimension)
    for dimension in dimensions:
        other = dimensions[dimensions != dimension]
        candidates = np.flatnonzero(np.all(within[:, other], axis=1))
        if candidates.size == 0:
            continue
        lower_distance = samples[candidates, dimension] - box.lower[dimension]
        upper_distance = box.upper[dimension] - samples[candidates, dimension]
        for distance in (lower_distance, upper_distance):
            for side in (distance < 0, distance >= 0):
                rows = np.flatnonzero(side)
                if rows.size:
                    # argmin returns the first minimum, so the first tied row wins.
                    shape[candidates[rows[np.argmin(np.abs(distance[rows]))]]] = True
    return shape


@dataclass(frozen=True, slots=True, eq=False)
class BoundingBoxRegion(ImmutableArrayRecord):
    """Axis-aligned candidate region inside a design domain.

    Attributes
    ----------
    bounds : Box
        Design domain, with positive width in every coordinate.
    box : Box | None, default=None
        Fitted box inside ``bounds``. None marks an uninitialized region, whose membership is
        ``bounds``.
    definition : RegionDefinition | None, default=None
        Retained evidence. None means that the region has no evidence.
    sampling_box_slack : float, default=0.0
        Fraction in [0, 1] from the fitted box (0) to the relaxed evidence box (1) for the
        sampling box; see :attr:`sampling_box`. It changes sampling proposals, not membership.
    trimming_options : PlanarTrimmingOptions, default=PlanarTrimmingOptions()
        Settings of the trimming proposals of this region.
    keep_only_defining_evidence : bool, default=False
        False keeps every earlier evidence row in a full update, so the evidence grows with
        every update. True keeps, after a full update (:meth:`update_candidate_space`, or
        :meth:`apply_trimming` without ``trial``), only the rows that define the box: the
        coordinate extrema of the inside rows and the face-support rows. The cost of an update
        then stops growing with the iteration count; in an example of 30 updates with 200 rows
        each, an update took 0.8 ms instead of 2.5 ms. Tradeoff (solution quality): a later
        mixed-label update can restrict the kept extrema without an interior row to keep, so
        the box can become smaller. The relaxed box of a positive ``sampling_box_slack`` and
        :attr:`plot_envelope` also see fewer outside rows. Growth keeps every row.

    Raises
    ------
    ValueError
        ``bounds`` has a zero-width coordinate, ``definition`` has another dimension,
        ``sampling_box_slack`` is outside [0, 1], or ``box`` is not inside ``bounds``.
    TypeError
        ``trimming_options`` is not a :class:`PlanarTrimmingOptions`, or
        ``keep_only_defining_evidence`` is not a Boolean.
    """

    bounds: Box
    box: Box | None = None
    definition: RegionDefinition | None = None
    sampling_box_slack: float = 0.0
    trimming_options: PlanarTrimmingOptions = field(default_factory=PlanarTrimmingOptions)
    keep_only_defining_evidence: bool = False
    # Sampling box of the evidence, filled at the first read. The region is immutable.
    _sampling_box_cache: Box | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _validate_region_fields(self.bounds, self.definition)
        if not isinstance(self.trimming_options, PlanarTrimmingOptions):
            raise TypeError("trimming_options must be PlanarTrimmingOptions")
        if not 0 <= self.sampling_box_slack <= 1:
            raise ValueError("sampling_box_slack must lie in [0, 1]")
        if self.box is not None:
            _validate_contained_box(self.bounds, self.box, "box")
        object.__setattr__(
            self,
            "keep_only_defining_evidence",
            _strict_logical(self.keep_only_defining_evidence, "keep_only_defining_evidence"),
        )
        ImmutableArrayRecord.__post_init__(self)

    @property
    def sampling_box(self) -> Box:
        """Proposal box between the fitted box and the relaxed evidence box.

        The box interpolates each bound with ``sampling_box_slack``: zero gives the fitted
        ``box``, and one gives the relaxed evidence box (see the module docstring), enlarged
        where needed to contain the fitted box. Without evidence, the relaxed endpoint is
        ``bounds``. An uninitialized region gives ``bounds`` for every slack.
        """
        if self.box is None:
            return self.bounds
        if self.definition is None:
            slack = self.sampling_box_slack
            return Box(
                self.box.lower * (1 - slack) + self.bounds.lower * slack,
                self.box.upper * (1 - slack) + self.bounds.upper * slack,
            )
        if self._sampling_box_cache is None:
            # The relaxed box scans every evidence row, so it is computed once per region.
            _, relaxed = _definition_boxes(self.definition, self.bounds)
            strict = self.box
            relaxed = Box(
                np.minimum(relaxed.lower, strict.lower), np.maximum(relaxed.upper, strict.upper)
            )
            slack = self.sampling_box_slack
            object.__setattr__(
                self,
                "_sampling_box_cache",
                Box(
                    strict.lower * (1 - slack) + relaxed.lower * slack,
                    strict.upper * (1 - slack) + relaxed.upper * slack,
                ),
            )
        assert self._sampling_box_cache is not None
        return self._sampling_box_cache

    @property
    def membership_box(self) -> Box:
        """Box outside which :meth:`classify` accepts no point: ``box``, or ``bounds`` before a fit.

        Classification is the inclusive test of this box, so the box is also the region.
        """
        return self.bounds if self.box is None else self.box

    @property
    def plot_envelope(self) -> Box:
        """Plotting box: the relaxed evidence box, enlarged to contain ``box``.

        Without evidence or without a fitted ``box``, the envelope is ``bounds``.

        Notes
        -----
        The relaxed box reaches from the inside evidence to the nearest outside evidence, so a
        grid over it shows the region and the nearby excluded evidence. The enlargement keeps
        the whole region visible when a caller constructs a box that its evidence does not
        span.
        """
        if self.definition is None or self.box is None:
            return self.bounds
        _, relaxed = _definition_boxes(self.definition, self.bounds)
        return Box(
            np.minimum(relaxed.lower, self.box.lower), np.maximum(relaxed.upper, self.box.upper)
        )

    @property
    def measure(self) -> float | None:
        """Volume of ``box``, or None before a fit. A flat box has volume zero."""
        return None if self.box is None else self.box.measure

    @property
    def active_design(self) -> FloatArray:
        """Inside evidence rows, shape ``(n_active, dimension)``; zero rows without evidence."""
        if self.definition is None:
            return np.empty((0, self.bounds.dimension), dtype=float)
        return self.definition.samples[self.definition.is_inside]

    @classmethod
    def fit(
        cls,
        bounds: Box,
        samples: ArrayLike,
        is_inside: ArrayLike,
        *,
        sampling_box_slack: float = 0.0,
        trimming_options: PlanarTrimmingOptions | None = None,
        keep_only_defining_evidence: bool = False,
    ) -> BoundingBoxRegion:
        """Fit the tight box of the inside samples.

        The new region keeps every supplied row as evidence and marks its face-support rows.

        Parameters
        ----------
        bounds : Box
            Design domain.
        samples : array_like
            Finite matrix with one sample per row and one column per coordinate.
        is_inside : array_like
            One Boolean label per row; at least one is True.
        sampling_box_slack : float, default=0.0
            As the class attribute.
        trimming_options : PlanarTrimmingOptions | None, default=None
            As the class attribute. None selects ``PlanarTrimmingOptions()``.
        keep_only_defining_evidence : bool, default=False
            As the class attribute. It acts in later full updates; the fit itself keeps every
            row.

        Returns
        -------
        BoundingBoxRegion
            Region fitted to the labeled samples.

        Raises
        ------
        ValueError
            The samples or labels are invalid, no row is inside, an inside row lies outside
            ``bounds``, or ``sampling_box_slack`` is outside [0, 1].
        TypeError
            ``trimming_options`` or ``keep_only_defining_evidence`` has the wrong type.
        """
        points = _points(samples, bounds.dimension)
        labels = _binary_labels(is_inside, points.shape[0])
        if labels.shape != (points.shape[0],):
            raise ValueError("is_inside must have one entry per sample")
        box = _fitted_box(bounds, points, labels)
        shape = _face_shape_rows(points, box)
        return cls(
            bounds,
            box,
            RegionDefinition(points, labels, shape),
            sampling_box_slack,
            PlanarTrimmingOptions() if trimming_options is None else trimming_options,
            keep_only_defining_evidence,
        )

    def generated(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike | None = None,
    ) -> BoundingBoxRegion:
        """Return a region fitted to these samples alone, with the same options.

        The earlier evidence is discarded. :meth:`fit` states the errors.

        Parameters
        ----------
        samples : array_like
            Finite matrix with one sample per row.
        is_inside : array_like | None, default=None
            One Boolean label per row. None labels every row inside.

        Returns
        -------
        BoundingBoxRegion
            New region fitted to the inside rows.
        """

        points = _points(samples, self.bounds.dimension)
        return type(self).fit(
            self.bounds,
            points,
            np.ones(points.shape[0], dtype=bool) if is_inside is None else is_inside,
            sampling_box_slack=self.sampling_box_slack,
            trimming_options=self.trimming_options,
            keep_only_defining_evidence=self.keep_only_defining_evidence,
        )

    def update_candidate_space(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike | None = None,
        trimming_information: object | None = None,
    ) -> BoundingBoxRegion:
        """Merge new labeled rows into the evidence and refit the box.

        The module docstring states the merge rule. With ``keep_only_defining_evidence``, the
        result keeps only its box-defining rows.

        Parameters
        ----------
        samples : array_like
            Finite matrix with one sample per row.
        is_inside : array_like | None, default=None
            One Boolean label per row. None labels every row inside.
        trimming_information : object | None, default=None
            Not used; the labels alone determine the refit.

        Returns
        -------
        BoundingBoxRegion
            New region with the same options.

        Raises
        ------
        ValueError
            The rows or labels are invalid, the merged evidence has no inside row, or a new
            inside row lies outside ``bounds``.
        """

        del trimming_information
        points, labels = _merge_labeled_evidence(self, samples, is_inside)
        return self.generated(points, labels)._with_defining_evidence()

    def trial_membership(self, samples: ArrayLike, is_inside: ArrayLike) -> BoolArray | None:
        """Return the membership of a trimming trial without building the trial region.

        For mixed labels, the result is the membership of ``samples`` in the box that
        ``apply_trimming(samples, is_inside, ...)`` would fit. It is exact, and its cost does
        not grow with the retained evidence. The result is None when the labels are not mixed,
        when the region is a subclass, which can change the fit, or when
        :func:`_mixed_update` cannot prove the box. The caller then builds the trial region.

        Parameters
        ----------
        samples : array_like
            Local component rows of the trial.
        is_inside : array_like
            Trial inside labels after the proposed removal.

        Returns
        -------
        BoolArray | None
            Inclusive membership of each row in the trial box, or None.

        Raises
        ------
        ValueError
            Invalid rows or labels, or a new inside row outside the domain, as in
            :meth:`apply_trimming`.
        """
        if type(self) is not BoundingBoxRegion:
            return None
        points = _points(samples, self.bounds.dimension)
        labels = _binary_labels(is_inside, points.shape[0])
        update = _mixed_update(self.bounds, points, labels)
        return None if update is None else update[2]

    def _fitted_membership(
        self, samples: FloatArray, is_inside: BoolArray, queries: FloatArray
    ) -> BoolArray:
        """Return which query rows lie in the box fitted to labeled samples.

        The evidence merge uses this test to restrict prior inside evidence. The built-in class
        fits only the box, without the region and its evidence record. A subclass can override
        :meth:`generated` or :meth:`classify`, so it fits and classifies in full.

        Parameters
        ----------
        samples : FloatArray
            Validated finite rows with one column per domain coordinate.
        is_inside : BoolArray
            Aligned inside labels with at least one True entry.
        queries : FloatArray
            Validated finite rows to test.

        Returns
        -------
        BoolArray
            Inclusive membership of each query row in the fitted box.

        Raises
        ------
        ValueError
            An inside row lies outside the domain, as in :meth:`fit`.
        """
        if type(self) is not BoundingBoxRegion:
            return self.generated(samples, is_inside).classify(queries).is_inside
        box = _fitted_box(self.bounds, samples, is_inside)
        return np.all((queries >= box.lower) & (queries <= box.upper), axis=1)

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Classify rows against :attr:`membership_box`, bounds included.

        Parameters
        ----------
        samples : array_like
            Finite matrix with one sample per row and one column per coordinate.

        Returns
        -------
        RegionClassification
            Membership and the largest bound violation of each row, normalized by the side
            length: at most zero inside and positive outside.

        Raises
        ------
        ValueError
            The samples are invalid, or a row lies so far outside the box that its normalized
            violation is not finite. :meth:`contains` gives the labels without this error.
        """
        points = _points(samples, self.bounds.dimension)
        if self.box is None:
            return RegionClassification(*self.bounds.classify(points))
        inside, score = self.box.classify(points)
        return RegionClassification(inside, score)

    def contains(self, samples: ArrayLike) -> BoolArray:
        """Return the membership labels of :meth:`classify`, without the scores.

        Parameters
        ----------
        samples : array_like
            Finite matrix with one sample per row and one column per coordinate.

        Returns
        -------
        BoolArray, shape (n_samples,)
            True for a row in :attr:`membership_box`, bounds included.

        Raises
        ------
        ValueError
            The samples are not a finite matrix with one column per coordinate.

        Notes
        -----
        The method computes no normalized violation score, so a row far outside the box cannot
        raise the score-range error of :meth:`classify`; the method labels that row outside.
        """
        return self.membership_box.contains(_points(samples, self.bounds.dimension))

    def initialize_from_box(self, initial_box: Box) -> BoundingBoxRegion:
        """Return a region fitted to the two corners of ``initial_box``, with the same options.

        Parameters
        ----------
        initial_box : Box
            Box inside ``bounds``.

        Returns
        -------
        BoundingBoxRegion
            Region whose box is ``initial_box``.

        Raises
        ------
        ValueError
            ``initial_box`` is not a :class:`Box` of the domain dimension inside ``bounds``.
        """
        _validate_contained_box(self.bounds, initial_box, "initial_box")
        return self.generated(initial_box.as_array())

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, tuple[object, ...]]:
        """Propose planar cuts that remove one row, with :attr:`trimming_options`.

        Parameters
        ----------
        samples : array_like
            All sample rows currently inside this component, in local coordinates.
        remove_index : int
            Zero-based index of the target row in ``samples``.
        is_keep : array_like
            One Boolean entry per row; True marks a preferred keep row.

        Returns
        -------
        tuple[BoolArray, tuple[object, ...]]
            Removal masks with shape ``(n_samples, n_proposals)`` and the aligned cuts, as
            :func:`~designoptpy.sso.regions.planar.planar_trimming_candidates` returns them.
            That function states the errors.
        """
        return planar_trimming_candidates(
            samples,
            remove_index,
            is_keep,
            reference_designs=self.trimming_options.reference_designs,
            trimming_slack=self.trimming_options.trimming_slack,
            consider_only_keep_in_slack=self.trimming_options.consider_only_keep_in_slack,
            normalize_variables=self.trimming_options.normalize_variables,
            tolerance=self.trimming_options.tolerance,
            maximum_candidates=self.trimming_options.maximum_candidates,
        )

    def apply_trimming(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[object],
        *,
        trial: bool = False,
    ) -> BoundingBoxRegion:
        """Merge the labels after the selected removals into the evidence and refit the box.

        A region with a box but no evidence starts from the two corners of its box.

        Parameters
        ----------
        samples : array_like
            Local component rows that refresh the evidence.
        is_inside : array_like
            Membership labels after the selected removals.
        information : sequence of object
            Not used; the labels alone determine the refit.
        trial : bool, default=False
            True returns a copy that only ranks this proposal. For the built-in class, it holds
            the same box as the full result, so its membership and measure are exact, but its
            ``definition`` is None. A subclass can override the fit, so it returns the full
            result.

        Returns
        -------
        BoundingBoxRegion
            Updated region with the same options. With ``keep_only_defining_evidence`` and
            ``trial=False``, it keeps only its box-defining rows.

        Raises
        ------
        TrimmingGeometryUnavailableError
            No inside evidence remains for a box fit.
        ValueError
            The rows or labels are invalid, or a new inside row lies outside ``bounds``.

        Notes
        -----
        A built-in trial copy with mixed labels takes its box from the new rows alone when
        :func:`_mixed_update` proves that the merge keeps that box and no bound is zero. The
        merge reorders the rows, so a zero bound could keep the other sign of zero there. The
        cost of the trial copy then does not grow with the retained evidence.
        """
        if trial and type(self) is BoundingBoxRegion:
            new_points = _points(samples, self.bounds.dimension)
            new_labels = _binary_labels(is_inside, new_points.shape[0])
            update = _mixed_update(self.bounds, new_points, new_labels)
            # The merge reorders the rows, so a zero bound can keep another sign of zero there.
            if update is not None and not (np.any(update[0] == 0.0) or np.any(update[1] == 0.0)):
                return replace(self, box=Box(update[0], update[1]), definition=None)
        seed = (
            self.generated(self.box.as_array())
            if self.box is not None and self.definition is None
            else self
        )
        points, labels = _merge_labeled_evidence(seed, samples, is_inside)
        if not np.any(labels):
            raise TrimmingGeometryUnavailableError("box trimming needs inside sample evidence")
        if trial and type(self) is BoundingBoxRegion:
            return replace(self, box=_fitted_box(self.bounds, points, labels), definition=None)
        result = self.generated(points, labels)
        return result if trial else result._with_defining_evidence()

    def _with_defining_evidence(self) -> BoundingBoxRegion:
        """Return this region with only its box-defining evidence rows when the option is set.

        Returns
        -------
        BoundingBoxRegion
            This region when ``keep_only_defining_evidence`` is false or no evidence exists.
            Otherwise the same box with the evidence rows that hold a coordinate extremum of
            the inside rows or are face-support rows, in their stored order.

        Notes
        -----
        The kept inside extrema span the box, so a refit from the kept rows alone gives the
        same box. The face-support rows keep the nearest evidence on both sides of each face.
        """
        if not self.keep_only_defining_evidence or self.definition is None:
            return self
        definition = self.definition
        shape = (
            np.zeros(definition.samples.shape[0], dtype=bool)
            if definition.is_shape is None
            else definition.is_shape
        )
        keep = shape.copy()
        inside_rows = np.flatnonzero(definition.is_inside)
        if inside_rows.size:
            inside = definition.samples[inside_rows]
            keep[inside_rows[np.argmin(inside, axis=0)]] = True
            keep[inside_rows[np.argmax(inside, axis=0)]] = True
        return replace(
            self,
            definition=RegionDefinition(
                definition.samples[keep], definition.is_inside[keep], shape[keep]
            ),
        )

    def expanded(self, growth_rate: float) -> BoundingBoxRegion:
        """Grow the box by ``growth_rate`` times the domain width of each axis, inside ``bounds``.

        The evidence keeps every row. Earlier rows inside the grown box become inside, and the
        two corners of the grown box join the evidence as inside rows. A zero rate and an
        uninitialized region return this region.

        Parameters
        ----------
        growth_rate : float
            Finite and nonnegative. A rate of one or more grows the box to ``bounds``.

        Returns
        -------
        BoundingBoxRegion
            New region with the same options.

        Raises
        ------
        ValueError
            ``growth_rate`` is negative or not finite.
        """
        if self.box is None:
            if not np.isfinite(growth_rate) or growth_rate < 0:
                raise ValueError("growth_rate must be nonnegative and finite")
            return self
        if growth_rate == 0:
            return self
        grown_box = grow_box(self.box, self.bounds, growth_rate)
        if self.definition is None:
            return self.generated(grown_box.as_array())
        evidence = np.vstack((self.definition.samples, grown_box.as_array()))
        labels = np.r_[grown_box.contains(self.definition.samples), [True, True]]
        return self.generated(evidence, labels)
