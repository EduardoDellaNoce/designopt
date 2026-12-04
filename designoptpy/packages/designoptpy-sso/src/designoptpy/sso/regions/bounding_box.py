# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Represent candidate regions with axis-aligned bounding boxes.

Inside sample rows fit the candidate box. Classification also enforces the outer design bounds.
A box uses the minimum and maximum retained coordinate on each axis.
The proposal box can relax these limits toward evidence or design bounds for sampling.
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
    tuple of FloatArray
        Coordinate minima and maxima of the inside rows, clipped to ``bounds``.

    Raises
    ------
    ValueError
        An inside row lies outside ``bounds``, or no row is inside.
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
    """Return the tight box of the inside rows, clipped to the design domain.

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
    Box
        Box of the coordinate extrema of the inside rows, clipped to ``bounds``.

    Raises
    ------
    ValueError
        An inside row lies outside ``bounds``, or no row is inside.
    """
    return Box(*_fitted_bounds(bounds, points, labels))


def _mixed_update(
    bounds: Box, points: FloatArray, labels: BoolArray
) -> tuple[FloatArray, FloatArray, BoolArray] | None:
    """Return the box of a mixed-label evidence update without merging the prior evidence.

    The update merges the new rows into the prior evidence and refits the box (see
    :func:`~designoptpy.sso.regions.base._merge_labeled_evidence`). This function finds the
    refitted box from the new rows alone, or returns ``None`` when it cannot prove the result.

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
    tuple or None
        Lower bounds, upper bounds, and the inclusive membership of each new row in the
        refitted box; or ``None``. ``None`` also means that the labels are not mixed; the
        caller then merges in full.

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
    only find more duplicates than the merge does, so a ``None`` result costs time but never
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
    """Mark the nearest sample on each side of every box face.

    Parameters
    ----------
    samples : FloatArray
        Finite sample matrix with one column per box coordinate.
    box : Box
        Box whose faces need shape evidence.

    Returns
    -------
    BoolArray
        Row mask for the nearest interior and exterior evidence at each face.

    Notes
    -----
    A row can support a face only when its other coordinates lie inside the box.
    This projection prevents an unrelated corner point from setting a face's evidence.
    The projection test uses inclusive coordinate comparisons only. It needs no normalized
    violation scores, so a far row cannot raise the score-range error of :meth:`Box.classify`.
    The first row at the smallest distance wins an exact tie, as in a stable distance sort.
    Geometric face distances alone select the rows; membership labels do not.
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
    """Axis-aligned candidate region bounded by a containing design space.

    ``box=None`` denotes an uninitialized region and classifies points inside the outer domain
    as inside. ``sampling_box_slack`` interpolates the strict candidate
    bounds toward the relaxed evidence box. Zero uses the candidate box; one uses
    the relaxed box, which can remain smaller than the design space.

    Attributes
    ----------
    bounds : Box
        Read-only outer design bounds.
    box : Box | None
        Current axis-aligned candidate bounds; ``None`` means uninitialized.
    definition : RegionDefinition | None
        Retained region data. ``None`` means the region has not been generated.
    sampling_box_slack : float
        Interpolation fraction in [0, 1], default zero. With definition evidence,
        the region interpolates toward its relaxed box. Without evidence, it uses the outer
        bounds.
        This changes sampling proposals, not candidate membership.
    trimming_options : PlanarTrimmingOptions
        Read-only validated removal-proposal settings owned by this region.
    keep_only_defining_evidence : bool
        If false, the default, a full update keeps every earlier evidence row, so the evidence
        grows with every update. If true, a full update (:meth:`update_candidate_space`, or
        :meth:`apply_trimming` without ``trial``) keeps only the rows that define the box:
        the coordinate extrema of the inside rows and the face-support rows of the shape mask.
        The merge and the refit then work on a bounded row set, so the cost of an update
        stops growing with the iteration count; in an example of 30 updates with 200 rows
        each, an update took 0.8 ms instead of 2.5 ms. Tradeoff (solution quality): a later
        mixed-label update can restrict the kept extrema without an interior row to keep, so
        the box can become smaller, and the relaxed box of a positive ``sampling_box_slack``
        and :attr:`plot_envelope` see fewer outside rows. Growth keeps its rows.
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
        """Validate constructor fields, normalize their values, and copy changeable data.

        No call-time inputs.

        The method reads the domain bounds, definition evidence, trimming controls, slack, and
        optional box. It requires matching dimensions, PlanarTrimmingOptions, and slack in
        [0, 1]. A supplied box must lie inside the domain. The box may be absent before
        reconstruction. Read-only storage protects retained coordinates without constructing
        new evidence.

        Returns
        -------
        None
            No return value.
        """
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
        """Return the proposal box interpolated by sampling-box slack.

        No call-time inputs.

        Zero slack uses the candidate box. One uses the relaxed evidence box,
        enlarged where needed to contain the candidate box. Without definition
        evidence, the relaxed endpoint is the outer design box. An uninitialized
        candidate uses the outer box for every slack value.

        Returns
        -------
        Box
            Axis-aligned proposal limits in design-variable order.

        Notes
        -----
        Relaxed evidence faces reach the nearest outside row whose other
        coordinates project inside the tight inside-evidence box. If no such row
        exists, data extrema set that face. Outer bounds clip the result.
        Endpoint interpolation widens the proposal envelope while preserving
        the fitted membership test.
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
        """Return the box outside which :meth:`classify` accepts no point.

        No call-time inputs.

        Returns
        -------
        Box
            The fitted ``box``, or the outer ``bounds`` before fitting. Classification is the
            exact inclusive test of this box, so the box is also the region itself.
        """
        return self.bounds if self.box is None else self.box

    @property
    def plot_envelope(self) -> Box:
        """Return the box that the candidate-space plotters cover with their grid.

        No call-time inputs.

        Without definition evidence or without a fitted ``box``, the property returns the outer
        ``bounds``. Otherwise it returns the relaxed evidence box of :func:`_definition_boxes`,
        clipped to ``bounds`` and enlarged where needed to contain the fitted ``box``.

        Returns
        -------
        Box
            Plotting box inside ``bounds`` that contains the region.

        Notes
        -----
        The relaxed box reaches from the inside evidence to the nearest outside evidence, so a
        grid over it shows the region and the nearby excluded evidence. An uninitialized region
        accepts the whole domain, so it uses ``bounds``. A fitted box is the box of its inside
        evidence, so the enlargement changes nothing for a region made by :meth:`fit`. It keeps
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
        """Return candidate hypervolume, or ``None`` before generation.

        No call-time inputs.

        Returns
        -------
        float | None
            Geometric measure, or ``None`` if unavailable.
        """
        return None if self.box is None else self.box.measure

    @property
    def active_design(self) -> FloatArray:
        """Return retained inside definition points.

        No call-time inputs.

        Returns
        -------
        FloatArray
            Retained inside evidence with shape ``(n_active, dimension)``.
        """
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
        """Fit the tight bounding box of labeled inside samples.

        Samples have one point per row. ``is_inside`` must have one label per row. At
        least one inside sample is required.

        Parameters
        ----------
        bounds : Box
            Lower and upper design bounds.
        samples : array_like
            Values with samples on the first axis.
        is_inside : array_like
            Boolean membership label for each sample row.
        sampling_box_slack : float
            Fraction in [0, 1], default zero. Zero uses the fitted box; one uses
            the relaxed evidence box. Outside projected evidence or data extrema
            set its faces, so one need not reach the outer design bounds.
        trimming_options : PlanarTrimmingOptions | None
            Owned proposal settings; None selects the default read-only record.
        keep_only_defining_evidence : bool, default=False
            Keep only the box-defining rows after each later full update (see the class
            attribute). The fit itself keeps every supplied row.

        Returns
        -------
        BoundingBoxRegion
            Region fitted to the supplied sample classifications.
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
        """Replace the definition from labeled samples, preserving options.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        is_inside : array_like or None
            One Boolean membership label per sample row. If ``None``, label every supplied sample as
            inside.

        Returns
        -------
        BoundingBoxRegion
            New box fitted to samples labeled inside.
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
        """Merge labeled evidence, letting new labels override repeated rows.

        When new evidence contains both inside and outside labels, its fitted
        geometry restricts prior inside evidence before refitting the merged
        definition. Object options remain attached to the new region.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        is_inside : array_like or None
            One Boolean membership label per sample row. If ``None``, label every supplied sample as
            inside.
        trimming_information : object | None
            Accepted but unused proposal descriptions. Labels determine the box refit.

        Returns
        -------
        BoundingBoxRegion
            Newly generated read-only region fitted to the supplied samples.
        """

        del trimming_information
        points, labels = _merge_labeled_evidence(self, samples, is_inside)
        return self.generated(points, labels)._with_defining_evidence()

    def trial_membership(self, samples: ArrayLike, is_inside: ArrayLike) -> BoolArray | None:
        """Return the membership of a trimming trial without building the trial region.

        For mixed labels, the method returns the membership of ``samples`` in the box that
        ``apply_trimming(samples, is_inside, ...)`` would fit. It returns ``None`` in three
        cases. The labels are not mixed. The region is a subclass that can change the fit. Or
        :func:`_mixed_update` cannot prove the box. The caller then builds the trial.

        Parameters
        ----------
        samples : array_like
            Local component rows of the trial.
        is_inside : array_like
            Trial inside labels after the proposed removal.

        Returns
        -------
        BoolArray or None
            Inclusive membership of each row in the trial box, or ``None``.

        Raises
        ------
        ValueError
            Invalid rows or labels, or a new inside row outside the domain, as in
            :meth:`apply_trimming`.

        Notes
        -----
        The membership equals that of the full refit exactly (see :func:`_mixed_update`).
        Its cost does not grow with the retained evidence. Component trimming ranks a box
        proposal on this membership and builds a trial region only when a ranking reads a
        measure.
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
        builds only the box of :meth:`fit`, not the region and its evidence record. A subclass
        can override :meth:`generated` or :meth:`classify`, so it fits and classifies in full.

        Parameters
        ----------
        samples : FloatArray
            Validated finite rows with one column per domain coordinate.
        is_inside : BoolArray
            Aligned inside labels with at least one true entry.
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
        """Classify points against the fitted box, inclusively.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.

        Returns
        -------
        RegionClassification
            Box-membership mask and signed boundary score for each sample row.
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
            Finite values with samples on the first axis and one column per coordinate.

        Returns
        -------
        BoolArray, shape (n_samples,)
            True for a row in :attr:`membership_box`, bounds included. The labels equal
            ``classify(samples).is_inside`` for every row.

        Raises
        ------
        ValueError
            The samples are not a finite matrix with one column per coordinate.

        Notes
        -----
        The method uses :meth:`~designoptpy.core.geometry.Box.contains`, the membership part
        of :meth:`~designoptpy.core.geometry.Box.classify`. It computes no normalized violation
        score, so a row far outside the box cannot raise the score-range error of
        :meth:`~designoptpy.core.geometry.Box.classify`; the method labels that row outside.
        """
        return self.membership_box.contains(_points(samples, self.bounds.dimension))

    def initialize_from_box(self, initial_box: Box) -> BoundingBoxRegion:
        """Initialize a separate region from a bounded local proposal box.

        Parameters
        ----------
        initial_box : Box
            Initial local envelope contained within the outer design domain.

        Returns
        -------
        BoundingBoxRegion
            Region initialized from the envelope, retaining all object options.
        """
        _validate_contained_box(self.bounds, initial_box, "initial_box")
        return self.generated(initial_box.as_array())

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, tuple[object, ...]]:
        """Propose removals using this region's validated trimming options.

        Parameters
        ----------
        samples : array_like
            All sample rows currently inside this component, in local coordinates.
        remove_index : int
            Zero-based rejected-row index within samples.
        is_keep : array_like
            Binary mask selecting retained data from the supplied rows.

        Returns
        -------
        tuple of numpy.ndarray and tuple
            Removal-mask columns and corresponding geometry description.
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
        """Refit the box from labels after selected proposal removals.

        Parameters
        ----------
        samples : array_like
            Local component rows used to refresh definition evidence.
        is_inside : array_like
            Membership labels after the selected removals.
        information : sequence of object
            Accepted but unused proposal descriptions. The supplied labels determine the refit.
        trial : bool, default=False
            If true, return a copy that only ranks this proposal. For the built-in class it
            holds the same fitted box, so its membership and measure equal those of the full
            result. It skips the evidence record and its face-support rows, so its
            ``definition`` is ``None``. A subclass can override the fit, so it returns the
            full result.

        Returns
        -------
        BoundingBoxRegion
            Updated region with the same validated configuration.

        Raises
        ------
        TrimmingGeometryUnavailableError
            No inside evidence remains for a box fit.

        Notes
        -----
        Plane proposals select sample removals. Their equations are not stored in a box region.
        Coordinate extrema of the merged inside evidence define the returned box.
        A mixed-label update also restricts prior inside evidence through the new fitted box.
        Component trimming ranks each proposal on a trial copy and then applies the selected
        proposal in full, so the retained region always carries its complete evidence.
        A built-in trial copy with mixed labels takes its box from the new rows alone. This
        happens when :func:`_mixed_update` proves that the merge keeps that box and no bound
        is zero. The merge reorders the rows, so a zero bound could keep the other sign of
        zero there. The cost of the trial copy then does not grow with the retained evidence.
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

        No call-time inputs.

        Returns
        -------
        BoundingBoxRegion
            This region when ``keep_only_defining_evidence`` is false or no evidence exists.
            Otherwise the same box with the evidence rows that hold a coordinate extremum of
            the inside rows or a face-support row of the shape mask, in their stored order.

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
        """Grow the fitted box by a fraction of full design-domain widths.

        Parameters
        ----------
        growth_rate : float
            Nonnegative expansion amount interpreted by the concrete region type.

        Returns
        -------
        BoundingBoxRegion
            New read-only region expanded within its design bounds.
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
