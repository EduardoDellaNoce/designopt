"""Represent candidate regions with axis-aligned bounding boxes.

Inside sample rows fit the candidate box. Classification also enforces the outer design bounds.
A box uses the minimum and maximum retained coordinate on each axis.
The proposal box can relax these limits toward evidence or design bounds for sampling.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike

from designopt.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designopt.core.geometry import Box, grow_box

from .base import (
    RegionClassification,
    RegionDefinition,
    TrimmingGeometryUnavailableError,
    _binary_labels,
    _definition_boxes,
    _merge_labeled_evidence,
    _points,
    _validate_contained_box,
    _validate_region_fields,
)
from .planar import planar_trimming_candidates
from .trimming import PlanarTrimmingOptions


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
    # Inclusive membership alone decides containment; violation scores are not needed.
    in_bounds = np.all((points >= bounds.lower) & (points <= bounds.upper), axis=1)
    if np.any(labels & ~in_bounds):
        raise ValueError("inside definition samples must lie inside candidate-region bounds")
    selected = points[labels]
    if selected.size == 0:
        raise ValueError("at least one definition sample must be inside")
    return Box(
        np.maximum(np.min(selected, axis=0), bounds.lower),
        np.minimum(np.max(selected, axis=0), bounds.upper),
    )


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
    violation scores, so a far row cannot raise
    the score-range error of :meth:`Box.classify`.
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
        interpolate toward its relaxed box. Without evidence, use outer bounds.
        This changes sampling proposals, not candidate membership.
    trimming_options : PlanarTrimmingOptions
        Read-only validated removal-proposal settings owned by this region.
    """

    bounds: Box
    box: Box | None = None
    definition: RegionDefinition | None = None
    sampling_box_slack: float = 0.0
    trimming_options: PlanarTrimmingOptions = field(default_factory=PlanarTrimmingOptions)

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        _validate_region_fields(self.bounds, self.definition)
        if not isinstance(self.trimming_options, PlanarTrimmingOptions):
            raise TypeError("trimming_options must be PlanarTrimmingOptions")
        if not 0 <= self.sampling_box_slack <= 1:
            raise ValueError("sampling_box_slack must lie in [0, 1]")
        if self.box is not None:
            _validate_contained_box(self.bounds, self.box, "box")
        ImmutableArrayRecord.__post_init__(self)

    @property
    def sampling_box(self) -> Box:
        """Return the proposal box interpolated by sampling-box slack.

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
        _, relaxed = _definition_boxes(self.definition, self.bounds)
        strict = self.box
        relaxed = Box(
            np.minimum(relaxed.lower, strict.lower), np.maximum(relaxed.upper, strict.upper)
        )
        slack = self.sampling_box_slack
        return Box(
            strict.lower * (1 - slack) + relaxed.lower * slack,
            strict.upper * (1 - slack) + relaxed.upper * slack,
        )

    @property
    def membership_box(self) -> Box:
        """Return the box outside which :meth:`classify` accepts no point.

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

        Without definition evidence or without a fitted ``box``, return the outer ``bounds``.
        Otherwise return the relaxed evidence box of :func:`_definition_boxes`, clipped to
        ``bounds`` and enlarged where needed to contain the fitted ``box``.

        Returns
        -------
        Box
            Plotting box inside ``bounds`` that contains the region.

        Notes
        -----
        The relaxed box reaches
        from the inside evidence to the nearest outside evidence, so a grid over it shows the
        region and the nearby excluded evidence. An uninitialized region accepts the whole
        domain, so it uses ``bounds``. A fitted box is the box of its inside evidence, so the
        enlargement changes nothing for a region made by :meth:`fit`. It keeps the whole
        region visible when a caller constructs a box that its evidence does not span.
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

        Returns
        -------
        float | None
            Geometric measure. If unavailable, return ``None``.
        """
        return None if self.box is None else self.box.measure

    @property
    def active_design(self) -> FloatArray:
        """Return retained inside definition points.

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
        return self.generated(points, labels)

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
        """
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
        return self.generated(points, labels)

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
        labels = np.r_[grown_box.classify(self.definition.samples)[0], [True, True]]
        return self.generated(evidence, labels)
