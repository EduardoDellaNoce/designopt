# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test bounding-box, convex-hull, and analytical candidate regions.

A candidate region classifies designs as inside or outside and reports a measure. Box and hull
regions fit their geometry to inside evidence. This file also covers the shared region evidence
record and the component layout.
"""

from __future__ import annotations

import pickle
from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.evaluation import DeficitScoringPolicy
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    AnalyticalRegion,
    BoundingBoxRegion,
    CandidateRegion,
    ComponentLayout,
    ConvexHullRegion,
    CornerRemovalRegion,
    PlanarRegion,
    RegionDefinition,
)
from designoptpy.sso.regions.base import RankDeficientEvidenceError
from designoptpy.sso.regions.corner import CornerCut
from designoptpy.sso.regions.geometry import (
    GeometryUnavailableError,
)


@pytest.mark.parametrize(
    "region_type", [BoundingBoxRegion, PlanarRegion, CornerRemovalRegion, ConvexHullRegion]
)
def test_ungenerated_regions_enforce_outer_bounds_and_unavailable_measure(
    region_type: type[BoundingBoxRegion]
    | type[ConvexHullRegion]
    | type[PlanarRegion]
    | type[CornerRemovalRegion],
) -> None:
    """An ungenerated region keeps outer-domain membership and reports no measure.

    Parameters
    ----------
    region_type : type
        Candidate-region class selected by pytest for the same public behavior.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents ungenerated regions from escaping bounds or claiming a known measure.
    """
    region = region_type(Box(np.zeros(2), np.ones(2)))
    classification = region.classify(np.array([[-1.0, -1.0], [0.5, 0.5], [2.0, 2.0]]))
    np.testing.assert_array_equal(classification.is_inside, [False, True, False])
    assert classification.score[1] <= 0.0
    assert np.all(classification.score[[0, 2]] > 0.0)
    assert region.active_design.shape == (0, 2)
    assert region.measure is None


@pytest.mark.parametrize(
    "region_type", [BoundingBoxRegion, ConvexHullRegion, PlanarRegion, CornerRemovalRegion]
)
def test_candidate_bounds_require_positive_width(
    region_type: type[BoundingBoxRegion]
    | type[ConvexHullRegion]
    | type[PlanarRegion]
    | type[CornerRemovalRegion],
) -> None:
    """A zero-width design interval cannot define a candidate domain.

    Parameters
    ----------
    region_type : type
        Candidate-region class selected by pytest for the same public behavior.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents zero-width coordinates from defining candidate domains.
    """
    with pytest.raises(ValueError, match="positive width"):
        region_type(Box(np.array([0.0, 1.0]), np.array([1.0, 1.0])))


@pytest.mark.parametrize(
    ("region_type", "field"),
    [
        (BoundingBoxRegion, "box"),
        (ConvexHullRegion, "sampling_bounds"),
        (PlanarRegion, "sampling_bounds"),
        (CornerRemovalRegion, "sampling_bounds"),
    ],
)
@pytest.mark.parametrize(
    "envelope",
    [Box(np.array([-0.5, 0.0]), np.array([0.5, 1.0])), Box(np.zeros(3), np.ones(3))],
)
def test_region_rejects_a_stored_box_outside_its_domain(
    region_type: type[BoundingBoxRegion]
    | type[ConvexHullRegion]
    | type[PlanarRegion]
    | type[CornerRemovalRegion],
    field: str,
    envelope: Box,
) -> None:
    """A stored candidate or proposal box must lie in the domain and match its dimension.

    Parameters
    ----------
    region_type : type
        Candidate-region class selected by pytest for the same public behavior.
    field : str
        Stored box field that must reject an outside or dimension-mismatched envelope.
    envelope : Box
        Deliberately outside or wrong-dimensional stored box.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents stored envelopes from escaping or mismatching the design domain.
    """
    with pytest.raises(ValueError, match=field):
        region_type(Box(np.zeros(2), np.ones(2)), **{field: envelope})


def test_bounding_box_fit_and_growth() -> None:
    """Fit only inside rows, then expand the box within its unit domain.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents box fits from using rejected rows or growing beyond outer bounds.

    The retained extrema are (0.2, 0.3) and (0.7, 0.8). Growth by 0.2 moves each face and
    clips it to [0, 1].
    """
    region = BoundingBoxRegion.fit(
        Box(np.zeros(2), np.ones(2)),
        np.array([[0.2, 0.3], [0.7, 0.8], [0.9, 0.1]]),
        [True, True, False],
    )
    classification = region.classify([[0.5, 0.5], [0.9, 0.5]])
    np.testing.assert_array_equal(classification.is_inside, [True, False])
    grown = region.expanded(0.2)
    assert grown.box is not None
    assert grown.box is not None
    np.testing.assert_allclose(grown.box.as_array(), [[0, 0.1], [0.9, 1]])


def test_bounding_box_generation_slack_update_and_growth() -> None:
    """Generation encloses the two kept points; slack expands only the sampling proposal.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents proposal slack from changing retained box geometry and measure.

    The kept corners [0, 0] and [2, 1] define area two. Unit slack permits the full supplied
    proposal domain. Replacement evidence moves the retained upper endpoint to two. Growth
    by one quarter of the five-unit domain adds 1.25 on each side, clipped at minus one.
    """

    points = np.array(
        [[0, 0], [2, 1], [-1, 0], [3, 1], [0, -2], [2, 4]],
        dtype=float,
    )
    labels = np.array([True, True, False, False, False, False])
    strict = BoundingBoxRegion(Box(np.array([-2.0, -3.0]), np.array([4.0, 5.0]))).generated(
        points, labels
    )
    relaxed = BoundingBoxRegion(
        Box(np.array([-0.5, -1.0]), np.array([2.5, 3.0])),
        sampling_box_slack=1.0,
    ).generated(points, labels)
    assert strict.box is not None
    np.testing.assert_allclose(strict.box.as_array(), [[0, 0], [2, 1]])
    np.testing.assert_allclose(strict.sampling_box.as_array(), [[0, 0], [2, 1]])
    np.testing.assert_allclose(relaxed.sampling_box.as_array(), [[-0.5, -1], [2.5, 3]])
    assert strict.measure == pytest.approx(2.0, abs=1e-12)
    assert strict.definition.is_shape.shape == (6,)  # type: ignore[union-attr]
    replacement = BoundingBoxRegion(Box(np.array([-1.0]), np.array([4.0]))).generated(
        [[0.0], [1.0]]
    )
    replacement = replacement.update_candidate_space([[2.0]], [True])
    replacement = replacement.expanded(0.25)
    assert replacement.box is not None
    np.testing.assert_allclose(replacement.box.as_array(), [[-1.0], [3.25]])


def test_expanded_fitted_box_samples_new_envelope() -> None:
    """A fitted box's proposal envelope follows its expanded geometry.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents fitted-box growth from retaining a stale sampling envelope.
    """
    region = BoundingBoxRegion.fit(Box([0], [1]), [[0.4], [0.6]], [True, True]).expanded(0.2)
    np.testing.assert_allclose(region.sampling_box.as_array(), [[0.2], [0.8]], atol=1e-12)


@pytest.mark.parametrize("constructor", [BoundingBoxRegion, ConvexHullRegion])
def test_generate_replaces_update_accumulates(
    constructor: type[BoundingBoxRegion] | type[ConvexHullRegion],
) -> None:
    """Regeneration discards prior evidence while incremental update retains it.

    Parameters
    ----------
    constructor : type
        Bounding-box or convex-hull region constructor selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents regeneration and incremental update from sharing evidence semantics.
    """
    first = constructor(Box([0], [1])).generated([[0.1], [0.4]])
    replacement = first.generated([[0.6], [0.9]])
    update = first.update_candidate_space([[0.6], [0.9]])
    assert not replacement.classify([[0.2]]).is_inside[0]
    assert update.classify([[0.2], [0.8]]).is_inside.all()


@pytest.mark.parametrize("labels", [[np.nan, 1], [2, 1], ["yes", "no"], [1 + 0j, 0j]])
@pytest.mark.parametrize("region_type", [BoundingBoxRegion, ConvexHullRegion])
def test_fitting_rejects_corrupt_raw_labels(
    labels: list[float | int | complex | str],
    region_type: type[BoundingBoxRegion]
    | type[ConvexHullRegion]
    | type[PlanarRegion]
    | type[CornerRemovalRegion],
) -> None:
    """Public fits reject invalid labels before Boolean conversion.

    Parameters
    ----------
    labels : list
        Deliberately invalid membership labels, including nonbinary or nonreal values.
    region_type : type
        Candidate-region class selected by pytest for the same public behavior.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents invalid labels from silently becoming Boolean fit evidence.
    """
    with pytest.raises(ValueError, match="is_inside"):
        region_type.fit(Box([0], [1]), [[0], [1]], labels)


def test_box_fit_rejects_inside_evidence_outside_declared_domain() -> None:
    """An outer-domain row cannot survive as an active inside design.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents out-of-domain designs from being retained as inside box evidence.
    """
    with pytest.raises(ValueError, match="inside"):
        BoundingBoxRegion.fit(Box([0], [1]), [[-1], [0.5]], [1, 1])
    region = BoundingBoxRegion.fit(Box([0], [1]), [[-1], [0.5], [0.75]], [0, 1, 1])
    np.testing.assert_allclose(region.active_design, [[0.5], [0.75]], atol=1e-12)


def test_box_apply_restricts_old_evidence_and_new_labels_override_duplicates() -> None:
    """Removed history cannot stretch a freshly trimmed sample-backed box.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents removed or duplicate history from stretching a newly trimmed box.
    """
    bounds = Box(np.array([0.0]), np.array([1.0]))
    original = BoundingBoxRegion.fit(bounds, [[0.0], [0.5], [1.0]], [True, True, True])
    updated = original.apply_trimming([[0.2], [0.8], [1.0]], [True, True, False], ())
    np.testing.assert_allclose(updated.box.as_array(), [[0.2], [0.8]], atol=1e-12)
    removed_endpoint = np.all(
        np.isclose(updated.definition.samples, [1.0], rtol=0, atol=1e-12), axis=1
    )
    assert np.any(removed_endpoint)
    assert not np.any(updated.definition.is_inside[removed_endpoint])
    np.testing.assert_array_equal(
        updated.classify([[0.0], [0.5], [1.0]]).is_inside, [False, True, False]
    )
    assert original.measure == pytest.approx(1.0)


def test_box_trial_copy_ranks_like_the_full_refit_without_evidence() -> None:
    """A box trial copy has the full refit's box, membership, and measure, but no evidence.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents lightweight box trials from changing full-refit membership or ranking.
    """
    bounds = Box(np.array([0.0]), np.array([1.0]))
    original = BoundingBoxRegion.fit(bounds, [[0.0], [0.5], [1.0]], [True, True, True])
    arguments = ([[0.2], [0.8], [1.0]], [True, True, False], ())
    full = original.apply_trimming(*arguments)
    trial = original.apply_trimming(*arguments, trial=True)
    assert trial.box == full.box
    assert trial.measure == full.measure
    queries = [[0.0], [0.2], [0.5], [0.8], [1.0]]
    np.testing.assert_array_equal(
        trial.classify(queries).is_inside, full.classify(queries).is_inside
    )
    assert trial.definition is None
    assert full.definition is not None
    new_rows = arguments[0]
    np.testing.assert_array_equal(
        original.trial_membership(new_rows, arguments[1]), full.classify(new_rows).is_inside
    )
    assert original.trial_membership(new_rows, [True, True, True]) is None


def test_box_outside_only_update_retains_other_history() -> None:
    """An outside-only label update removes its duplicate while preserving other rows.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents an outside-only update from deleting unrelated retained history.
    """
    bounds = Box(np.array([0.0]), np.array([1.0]))
    original = BoundingBoxRegion.fit(bounds, [[0.0], [0.5], [1.0]], [True, True, True])
    updated = original.apply_trimming([[1.0]], [False], ())
    np.testing.assert_allclose(updated.box.as_array(), [[0.0], [0.5]], atol=1e-12)
    np.testing.assert_array_equal(
        updated.classify([[0.0], [0.5], [1.0]]).is_inside, [True, True, False]
    )


def test_convex_hull_membership() -> None:
    """Distinguish a triangle's interior from a point inside only its bounding box.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents convex-hull membership from using the rectangular envelope alone.

    Convex-hull membership requires every facet inequality, not only coordinate bounds.
    """
    points = np.array([[0, 0], [1, 0], [0, 1], [0.2, 0.2]])
    region = ConvexHullRegion.fit(Box(np.zeros(2), np.ones(2)), points, np.ones(4, dtype=bool))
    classification = region.classify([[0.2, 0.2], [0.8, 0.8]])
    np.testing.assert_array_equal(classification.is_inside, [True, False])


def test_convex_hull_shape_marks_only_vertices_and_uses_physical_units() -> None:
    """Retain interior active designs without calling them shape vertices.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents interior evidence from becoming shape vertices or changing physical area.

    The right triangle has perpendicular sides 10 and 100, so its area is 10 * 100 / 2 =
    500.
    """

    points = np.array(
        [[10, 100], [20, 100], [10, 200], [12, 120]],
        dtype=float,
    )
    hull = ConvexHullRegion.fit(
        Box(np.array([10.0, 100.0]), np.array([20.0, 200.0])),
        points,
        np.ones(4, dtype=bool),
        normalize_variables=True,
    )
    assert hull.measure == pytest.approx(500.0, abs=1e-7)
    assert hull.definition is not None
    np.testing.assert_array_equal(hull.definition.is_shape, [True, True, True, False])
    np.testing.assert_array_equal(
        hull.classify([[12, 120], [18, 180], [20, 100]]).is_inside,
        [True, False, True],
    )


_SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
_ROTATION = np.array([[np.cos(0.37), -np.sin(0.37)], [np.sin(0.37), np.cos(0.37)]])


@pytest.mark.parametrize(
    ("scale", "transform", "translation"),
    [
        (1.0, np.eye(2), np.zeros(2)),
        (3.0, _ROTATION, np.array([1e12, -1e12])),
        (8.0, np.eye(2), np.array([1e15, -1e15])),
        (1e-15, np.eye(2), np.zeros(2)),
    ],
)
@pytest.mark.parametrize("normalize_variables", [False, True])
@pytest.mark.parametrize("reverse_vertices", [False, True])
def test_convex_hull_classification_is_translation_and_scale_invariant(
    scale: float,
    transform: np.ndarray,
    translation: np.ndarray,
    normalize_variables: bool,
    reverse_vertices: bool,
) -> None:
    """A transformed unit square classifies the same transformed queries in every hull setting.

    Parameters
    ----------
    scale : float
        Finite coordinate or objective scale used by the controlled numerical fixture.
    transform : numpy.ndarray
        Worksheet transform called with an archive member name and its XML bytes.
    translation : numpy.ndarray
        Finite translation vector applied equally to hull evidence and query designs.
    normalize_variables : bool
        Whether to compute the controlled geometry in normalized coordinates.
    reverse_vertices : bool
        Whether to reverse the supplied hull-evidence row order.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents coordinate transforms or vertex order from changing hull classification.

    The center is inside, a point beyond one edge is outside, and a vertex stays on the
    hull.
    """
    vertices = scale * (_SQUARE @ transform.T) + translation
    queries = np.array([[0.5, 0.5], [1.5, 0.5], [1.0, 1.0], [-0.25, 0.5]])
    queries = scale * (queries @ transform.T) + translation
    bounds = Box(np.min(vertices, axis=0) - scale, np.max(vertices, axis=0) + scale)
    region = ConvexHullRegion.fit(
        bounds,
        vertices[::-1] if reverse_vertices else vertices,
        np.ones(4, dtype=bool),
        normalize_variables=normalize_variables,
    )
    classification = region.classify(queries)
    np.testing.assert_array_equal(classification.is_inside, [True, False, True, False])
    assert classification.score[0] < 0.0
    assert classification.score[1] > 0.0


def test_normalized_anisotropic_hull_is_immutable_and_has_analytic_measure() -> None:
    """Normalization supports a rectangle with widely different units.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents anisotropic normalization from corrupting measure or mutable geometry.

    The rectangle's physical widths are one and 1e-15. Their product gives area 1e-15 after
    normalized fitting.
    """
    points = np.array([[0, 0], [1, 0], [1, 1e-15], [0, 1e-15]])
    region = ConvexHullRegion.fit(
        Box([0, 0], [1, 1e-15]), points, np.ones(4, dtype=bool), normalize_variables=True
    )
    assert region.measure == pytest.approx(1e-15, rel=1e-12, abs=0)
    assert region.classify([[0.5, 0.5e-15]]).is_inside[0]
    with pytest.raises(ValueError):
        region.vertices[:] = 0
    with pytest.raises(ValueError):
        region.equations[:] = 0


def test_balanced_simplex_has_analytic_normalized_measure() -> None:
    """A four-dimensional unit simplex has fraction 1/24 in a unit-volume box.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents balanced coordinate scales from changing a simplex's analytic volume.

    A d-dimensional unit simplex has volume 1/d!. The product of the chosen physical widths
    is one.
    """
    widths = np.array([1e3, 1e3, 1e-3, 1e-3])
    points = np.vstack((np.zeros(4), np.diag(widths)))
    hull = ConvexHullRegion.fit(
        Box(np.zeros(4), widths), points, [True] * 5, normalize_variables=True
    )
    assert hull.measure == pytest.approx(1.0 / 24.0, rel=1e-12)
    assert hull.classify((widths / 8.0)[None, :]).is_inside[0]


def test_normalized_hull_keeps_a_representable_area_in_an_overflowing_domain() -> None:
    """A hull area of 5e299 stays available although the domain area 1e310 overflows.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The triangle with legs 1e150 lies in ``[0, 1e155]**2``. Its unit-domain area is 5e-11,
    and the physical area is 5e-11 * 1e310 = 5e299.

    Regression: Prevents the plain side-length product 1e310 from overflowing to infinity
    and reporting the representable hull area as unavailable (``measure=None``).
    """
    points = np.array([[0.0, 0.0], [1e150, 0.0], [0.0, 1e150]])
    hull = ConvexHullRegion.fit(
        Box(np.zeros(2), np.full(2, 1e155)), points, [True] * 3, normalize_variables=True
    )
    assert hull.measure == pytest.approx(5e299, rel=1e-12)


def test_physical_hull_with_an_overflowing_volume_keeps_its_membership() -> None:
    """A physical-coordinate hull whose volume overflows fits, without a measure.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The simplex of the origin and the six axis points 1e60 has representable facets and the
    volume 1e360 / 720, above the float64 range. A point inside the simplex has coordinates
    whose sum is at most 1e60.

    Regression: Prevents the default physical-coordinate fit from raising ValueError for the
    infinite Qhull volume instead of storing ``volume=None`` and keeping the membership.
    """
    points = np.vstack((np.zeros(6), 1e60 * np.eye(6)))
    hull = ConvexHullRegion.fit(Box(np.zeros(6), np.full(6, 1e60)), points, [True] * 7)
    assert hull.measure is None
    np.testing.assert_array_equal(
        hull.classify(np.array([np.full(6, 1e59), np.full(6, 5e59)])).is_inside, [True, False]
    )


def test_subnormal_normalized_hull_reports_unrepresentable_physical_facets() -> None:
    """The finite length cannot justify infinite inverse-width facet coefficients.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents unrepresentable physical facets from appearing as valid hull geometry.
    """
    with pytest.raises(GeometryUnavailableError, match="physical hull facet") as caught:
        ConvexHullRegion.fit(
            Box([0.0], [1e-320]), [[2e-321], [8e-321]], [True, True], normalize_variables=True
        )
    assert caught.value.status == "arithmetic-unavailable"


def test_thin_normalized_hull_reports_facets_that_disagree_with_its_evidence() -> None:
    """The unit coordinate (y + 1.5) / 3 of this triangle lies near 0.5.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents inconsistent transformed facets from silently disagreeing with evidence.

    A normalized fit computes the facet offsets at this magnitude and transforms them back
    to physical coordinates, so each physical offset rounds by up to about 1e-16. The
    physical allowance is 64 * eps times the largest of |x| @ |normal|, |normal| @
    ptp(points), and |offset|. The triangle lies at y = 0 and is 1e-4 thick, so for a
    slanted facet these terms are at most 1e-4 and the allowance is about 1.4e-18. The
    vertex residuals of the slanted facets, about 8.7e-17, exceed it about 60 times.
    """
    with pytest.raises(GeometryUnavailableError) as caught:
        ConvexHullRegion.fit(
            Box([-2.0, -1.5], [2.0, 1.5]),
            [[-1.0, 0.0], [0.0, 0.0001], [1.0, 0.0]],
            [True, True, True],
            normalize_variables=True,
        )
    assert caught.value.status == "hull-consistency"


@pytest.mark.parametrize("width", [1.0, 1e-20])
@pytest.mark.parametrize("normalize_direction", [False, True])
def test_square_hull_growth_preserves_direction_after_unit_change(
    width: float, normalize_direction: bool
) -> None:
    """Positive growth expands a symmetric square by a Euclidean unit direction.

    Parameters
    ----------
    width : float
        Finite positive domain width; cases change physical units without changing unit
        coordinates.
    normalize_direction : bool
        Whether hull growth normalizes directions by domain widths.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents unit changes from reversing or rescaling symmetric hull growth.
    """
    domain = Box([0.0, 0.0], [width, width])
    points = width * np.array([[0.4, 0.4], [0.6, 0.4], [0.4, 0.6], [0.6, 0.6]])
    region = ConvexHullRegion.fit(
        domain,
        points,
        [True] * 4,
        normalize_variables=True,
        normalize_growth_direction=normalize_direction,
    )
    grown = region.expanded(0.1)
    np.testing.assert_allclose(
        domain.unit_coordinates(grown.sampling_box.as_array()),
        [[0.32928932188134525, 0.32928932188134525], [0.6707106781186548, 0.6707106781186548]],
        atol=1e-12,
    )
    assert grown.classify(points).is_inside.all()


def test_hull_membership_tolerance_is_retained_and_outer_bounds_stay_hard() -> None:
    """A chosen facet tolerance accepts nearby hull points inside the outer domain.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents retained facet tolerance from relaxing the hard outer domain.
    """
    points = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    region = ConvexHullRegion.fit(
        Box([0, 0], [1, 1]), points, [1, 1, 1, 1], classification_tolerance=0.01
    )
    probes = [[0.5, 0.5], [0.8, 0.5], [0.805, 0.5], [0.82, 0.5], [1.001, 0.5]]
    np.testing.assert_array_equal(
        region.classify(probes).is_inside, [True, True, True, False, False]
    )
    assert region.classify(probes).score[2] <= 0
    assert region.generated(points).classify([[0.805, 0.5]]).is_inside[0]
    assert region.expanded(0).classify([[0.805, 0.5]]).is_inside[0]


def test_hull_pickle_retains_independent_read_only_geometry() -> None:
    """Hull vertices and facets remain independent copies after saving and restoring the
    region.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents pickle restoration from exposing mutable or aliased hull arrays.
    """
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    region = ConvexHullRegion.fit(Box([0, 0], [1, 1]), points, [1, 1, 1, 1])
    points[:] = 0.5
    restored = pickle.loads(pickle.dumps(region))
    np.testing.assert_array_equal(restored.classify([[0.1, 0.9], [1.1, 0.5]]).is_inside, [1, 0])
    with pytest.raises(ValueError):
        restored.vertices[0, 0] = 0.5
    with pytest.raises(ValueError):
        restored.equations[0, 0] = 0.5


def test_hull_apply_restricts_history_using_new_inside_evidence() -> None:
    """A new triangle removes old corner evidence while retaining interior history.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents trimmed hull history from retaining excluded corners or duplicate labels.
    """
    bounds = Box(np.zeros(2), np.ones(2))
    original = ConvexHullRegion.fit(
        bounds,
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.4, 0.4]],
        np.ones(5, dtype=bool),
    )
    updated = original.apply_trimming(
        [[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [1.0, 1.0]],
        [True, True, True, False],
        (),
    )
    assert updated.measure == pytest.approx(0.18, abs=1e-12)
    np.testing.assert_array_equal(
        updated.classify([[0.4, 0.4], [0.7, 0.7], [0.0, 0.0], [0.2, 0.2]]).is_inside,
        [True, False, False, True],
    )
    duplicate = np.all(
        np.isclose(updated.definition.samples, [1.0, 1.0], rtol=0, atol=1e-12), axis=1
    )
    assert np.any(duplicate)
    assert not np.any(updated.definition.is_inside[duplicate])
    assert original.measure == pytest.approx(1.0)


def test_hull_inside_only_update_can_use_full_dimensional_history() -> None:
    """A sparse all-inside update merges history without requiring a separate fresh hull.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents sparse inside-only updates from discarding full-dimensional history.
    """
    bounds = Box(np.zeros(2), np.ones(2))
    original = ConvexHullRegion.fit(
        bounds,
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        np.ones(4, dtype=bool),
    )
    updated = original.apply_trimming([[0.4, 0.4]], [True], ())
    assert updated.measure == pytest.approx(1.0)
    np.testing.assert_array_equal(
        updated.classify([[0.0, 0.0], [1.0, 1.0], [0.4, 0.4]]).is_inside, [True, True, True]
    )


def test_normalized_hull_apply_preserves_a_full_dimensional_tiny_span() -> None:
    """Normalization keeps a thin physical triangle representable during trimming.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents normalized trimming from collapsing a representable tiny-span triangle.
    """
    bounds = Box([0.0, 0.0], [1e-18, 1.0])
    region = ConvexHullRegion(bounds, normalize_variables=True).initialize_from_box(bounds)
    trial = region.apply_trimming(
        [[0.0, 0.0], [1e-18, 0.0], [0.0, 1.0], [1e-18, 1.0]],
        [True, True, True, False],
        (),
    )
    np.testing.assert_array_equal(
        trial.classify([[0.25e-18, 0.25], [0.75e-18, 0.75]]).is_inside, [True, False]
    )
    assert trial.measure == pytest.approx(5e-19, rel=1e-12, abs=0.0)


def test_pending_hull_is_its_box_and_a_consistent_refresh_keeps_the_box() -> None:
    """A hull initialized from [0.3, 0.7]^2 is that box until evidence removes volume.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents pending hull refresh from shrinking an unchanged seed box.

    Its measure is the box area 0.16, and growth by 0.1 moves each face to [0.2, 0.8]^2 with
    area 0.36. Interior samples that are all inside fit the box corners too, so the
    refreshed hull keeps the area 0.36 instead of shrinking to the sample hull.
    """
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    region = ConvexHullRegion(bounds).initialize_from_box(Box([0.3, 0.3], [0.7, 0.7]))
    assert region.measure == pytest.approx(0.16, abs=1e-12)
    grown = region.expanded(0.1)
    assert grown.vertices is None
    np.testing.assert_allclose(grown.sampling_box.as_array(), [[0.2, 0.2], [0.8, 0.8]])
    assert grown.measure == pytest.approx(0.36, abs=1e-12)
    samples = np.random.default_rng(3).uniform(0.4, 0.6, (30, 2))
    refreshed = grown.apply_trimming(samples, np.ones(30, dtype=bool), ())
    assert refreshed.measure == pytest.approx(0.36, abs=1e-12)
    assert refreshed.classify([[0.2, 0.2], [0.8, 0.8]]).is_inside.all()


def test_flat_pending_hull_has_flat_box_membership_and_zero_measure() -> None:
    """A point seed is the point: it accepts only itself and has measure zero.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a point seed from admitting other points or claiming positive measure.
    """
    region = ConvexHullRegion(Box([0.0, 0.0], [1.0, 1.0])).initialize_from_box(
        Box([0.4, 0.5], [0.4, 0.5])
    )
    np.testing.assert_array_equal(
        region.classify([[0.4, 0.5], [0.2, 0.5]]).is_inside, [True, False]
    )
    assert region.measure == 0.0


def test_pending_hull_fit_beyond_the_corner_limit_reports_work_limit() -> None:
    """A 17-variable box has 2**17 = 131,072 corners, more than the limit of 100,000.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents pending-hull corner enumeration from exceeding its explicit work limit.
    """
    bounds = Box(np.zeros(17), np.ones(17))
    region = ConvexHullRegion(bounds).initialize_from_box(bounds)
    with pytest.raises(GeometryUnavailableError) as unavailable:
        region.apply_trimming(np.full((1, 17), 0.5), [True], ())
    assert unavailable.value.status == "work-limit"


def test_hull_variant_score_policy_changes_the_score_but_not_the_labels() -> None:
    """The point (1.2, 0.5) violates only the facet x <= 1 of the unit square, by 0.2.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents hull variant scoring from changing labels or ignoring score weights.

    The default variant score is the Euclidean norm of the facet violations, 0.2. With
    weight three, the norm becomes 0.6. Inside rows score the negative geometric mean of
    their margins.
    """
    square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    domain = Box([-1.0, -1.0], [2.0, 2.0])
    plain = ConvexHullRegion.fit(domain, square, [True] * 4, classification_tolerance=0.0)
    variant = replace(plain, compute_variant_score=True)
    weighted = replace(
        plain, compute_variant_score=True, variant_score_policy=DeficitScoringPolicy(3.0)
    )
    probes = [[1.2, 0.5], [0.5, 0.5]]
    np.testing.assert_array_equal(variant.classify(probes).is_inside, [False, True])
    np.testing.assert_array_equal(weighted.classify(probes).is_inside, [False, True])
    assert variant.classify(probes).score[0] == pytest.approx(0.2, abs=1e-12)
    assert weighted.classify(probes).score[0] == pytest.approx(0.6, abs=1e-12)
    assert variant.classify(probes).score[1] == pytest.approx(-0.5, abs=1e-12)
    with pytest.raises(TypeError, match="variant_score_policy"):
        replace(plain, variant_score_policy="max")  # type: ignore[arg-type]


@pytest.mark.parametrize("scores", [[np.nan, -1.0], [1j, -1.0], ["low", "high"]])
def test_analytical_scores_that_are_not_real_numbers_raise(
    scores: list[float | complex | str],
) -> None:
    """A NaN, complex, or text score is a failed evaluation, not an outside label.

    Parameters
    ----------
    scores : list
        Invalid analytical scores containing NaN, complex values, or text.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents malformed analytical scores from silently becoming outside labels.
    """
    region = AnalyticalRegion(Box([0.0], [1.0]), score_function=lambda samples: scores)
    with pytest.raises(ValueError, match="real scores without NaN"):
        region.classify([[0.2], [0.8]])


def test_analytical_infinite_scores_keep_their_labels() -> None:
    """Negative infinity is inside and positive infinity is outside.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents infinite analytical scores from losing their satisfaction signs.
    """
    region = AnalyticalRegion(
        Box([0.0], [1.0]), score_function=lambda samples: np.array([-np.inf, np.inf])
    )
    np.testing.assert_array_equal(region.classify([[0.2], [0.8]]).is_inside, [True, False])


def test_analytical_region_supports_queries_but_rejects_mutation() -> None:
    """Expose the minimal required interface while keeping test-only limits explicit.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents analytical queries from allowing mutation or unsupported updates.
    """

    definition = RegionDefinition(
        np.array([[0.25], [0.75]]),
        np.array([True, False]),
        np.array([True, True]),
    )
    region = AnalyticalRegion(
        Box(np.array([0.0]), np.array([1.0])),
        score_function=lambda samples: samples[:, 0] - 0.5,
        sampling_bounds=Box(np.array([0.1]), np.array([0.9])),
        definition=definition,
    )
    assert isinstance(region, CandidateRegion)
    assert region.definition is not None
    np.testing.assert_allclose(region.definition.samples, [[0.25], [0.75]], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(region.definition.is_inside, [True, False])
    np.testing.assert_array_equal(region.definition.is_shape, [True, True])
    for values in (
        region.definition.samples,
        region.definition.is_inside,
        region.definition.is_shape,
    ):
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values.flat[0] = 0
    np.testing.assert_array_equal(
        region.classify([[0.25], [0.75], [1.25]]).is_inside,
        [True, False, False],
    )
    assert region.measure is None
    with pytest.raises(NotImplementedError, match="does not support updates"):
        region.update_candidate_space([[0.5]], [True])
    with pytest.raises(NotImplementedError, match="does not support expansion"):
        region.expanded(0.1)


def test_definition_rejects_nonfinite_evidence() -> None:
    """Public evidence records reject a NaN coordinate at construction.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents nonfinite coordinates from entering region evidence records.
    """
    with pytest.raises(ValueError, match="finite"):
        RegionDefinition([[np.nan]], [True])


@pytest.mark.parametrize("labels", [[np.nan], [2], [1j], ["yes"]])
def test_definition_rejects_labels_that_are_not_binary(
    labels: list[float | int | complex | str],
) -> None:
    """NaN, integer two, complex, and text labels cannot become region membership.

    Parameters
    ----------
    labels : list
        Deliberately invalid membership labels, including nonbinary or nonreal values.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents nonbinary labels from silently entering region evidence records.
    """
    with pytest.raises(ValueError, match="is_inside"):
        RegionDefinition([[0.0]], labels)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_region_update_rejects_nonfinite_design_coordinates(value: float) -> None:
    """A NaN or infinite coordinate is rejected at the common sample boundary.

    Parameters
    ----------
    value : float
        NaN, positive infinity, or negative infinity used as a design coordinate.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents nonfinite design coordinates from reaching region updates.
    """
    with pytest.raises(ValueError, match="samples"):
        PlanarRegion(Box([0], [1])).update_candidate_space([[value]])


def test_region_equality_uses_exact_sample_shape_and_content() -> None:
    """Ordinary snapshot equality remains exact rather than numerically approximate.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents approximate or shape-blind equality of region evidence snapshots.
    """
    first = RegionDefinition([[0.2], [0.8]], [1, 1])
    assert first == RegionDefinition(np.array([[0.2], [0.8]]), [True, True])
    assert first != RegionDefinition([[0.2], [0.800000000001]], [1, 1])


def test_component_layout_rejects_lossy_or_incomplete_inputs() -> None:
    """Indices and dimensions are validated before integer conversion.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents lossy component-index conversion and incomplete coordinate coverage.
    """

    with pytest.raises(ValueError, match="finite nonnegative integers"):
        ComponentLayout((np.array([0.9]), np.array([1.1])), 2)
    with pytest.raises(ValueError, match="positive non-Boolean integer"):
        ComponentLayout((np.array([0]),), True)
    with pytest.raises(ValueError, match="positive non-Boolean integer"):
        ComponentLayout((np.array([0]),), 1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing"):
        ComponentLayout((np.array([0]),), 2)


def test_component_layout_stores_read_only_snapshots() -> None:
    """Caller aliases and returned arrays cannot change a read-only layout.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents caller aliases from mutating stored component indices.
    """

    source = np.array([0, 1])
    layout = ComponentLayout((source,), 2)
    source[0] = 1
    np.testing.assert_array_equal(layout.indices[0], [0, 1])
    assert not layout.indices[0].flags.writeable
    with pytest.raises(ValueError):
        layout.indices[0][0] = 1


def test_hull_rank_overflow_is_reported_as_unavailable_not_rank_deficient() -> None:
    """A hull trial whose rank arithmetic overflows is never called rank-deficient.

    Returns
    -------
    None
        Assertions check the trial result of a one-variable and a two-variable hull.

    Notes
    -----
    Component trimming rejects a rank-deficient trial and keeps the search complete, so a
    false rank-deficient answer would hide an arithmetic failure. On ``[0, 1e308]``, one row
    at zero and ten rows at ``1e308`` span an interval of length ``1e308``, but the largest
    singular value of their offsets, ``sqrt(10) * 1e308``, overflows. The one-variable trial
    must give the interval. In two variables, offsets of ``2e308`` overflow, and the trial
    must report unavailable geometry. Three more cases overflow later in the arithmetic: the
    triangle ``(0, 0), (8e307, 0), (0, 8e307)``, whose rank tolerance overflowed when the row
    count was multiplied first; the interval ``[-1e308, 1e308]``, whose length overflows; and a
    normalized fit whose domain width is infinite. None is called rank-deficient, and none
    raises a plain ``ValueError``.

    Regression: Prevents an overflowing singular value, tolerance, width, or interval length
    from giving a low rank, which made trimming report a complete search with a rejected
    trial instead of unavailable geometry.
    """
    line = ConvexHullRegion(Box([0.0], [1e308]))
    rows = np.array([[0.0]] + [[1e308]] * 10)
    trial = line.apply_trimming(rows, np.ones(rows.shape[0], dtype=bool), (), trial=True)
    assert trial.measure == 1e308
    plane = ConvexHullRegion(Box([-1e308, -1.0], [1e308, 1.0]))
    rows = np.array([[-1e308, 0.0], [1e308, 0.0], [0.0, 1.0]])
    with pytest.raises(GeometryUnavailableError) as unavailable:
        plane.apply_trimming(rows, np.ones(3, dtype=bool), (), trial=True)
    assert unavailable.value.status == "arithmetic-unavailable"
    assert not isinstance(unavailable.value, RankDeficientEvidenceError)
    late_overflows = (
        (Box([0.0, 0.0], [1e308, 1e308]), [[0.0, 0.0], [8e307, 0.0], [0.0, 8e307]], False),
        (Box([-1e308], [1e308]), [[-1e308], [0.0], [1e308]], False),
        (Box([-1e308, -1.0], [1e308, 1.0]), [[-1e307, 0.0], [1e307, 0.0], [0.0, 1.0]], True),
    )
    for bounds, case_rows, normalized in late_overflows:
        region = ConvexHullRegion(bounds, normalize_variables=normalized)
        with pytest.raises(GeometryUnavailableError) as unavailable:
            region.apply_trimming(np.array(case_rows), np.ones(3, dtype=bool), (), trial=True)
        assert not isinstance(unavailable.value, RankDeficientEvidenceError)


def test_label_query_returns_classify_labels_without_score_errors() -> None:
    """Check that the label-only query of box, hull, and corner regions labels as classify does.

    Regression: ``contains`` returns other labels than ``classify``, or raises the score-range
    error of the box score for a row that it can label from comparisons alone.

    Notes
    -----
    The unit square holds a fitted box, a triangle hull, and a corner region with one removed
    orthant above ``(0.5, 0.5)``. The query grid holds rows on every boundary and outside the
    domain, so it tests ties and hard bounds. In the tiny domain ``[0, 1e-300]**2``, the row
    ``(1e300, 0)`` has a normalized box violation that overflows, so ``classify`` raises; its
    label from comparisons is outside.
    """
    bounds = Box(np.zeros(2), np.ones(2))
    samples = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.9, 0.9]])
    labels = np.array([True, True, True, False])
    corner = CornerRemovalRegion(bounds).generated(
        samples,
        (CornerCut(np.array([0.5, 0.5]), np.array([True, True])),),
        envelope=bounds,
    )
    regions = [
        BoundingBoxRegion.fit(bounds, samples, labels),
        ConvexHullRegion.fit(bounds, samples, labels),
        ConvexHullRegion.fit(bounds, samples, labels, compute_variant_score=True),
        corner,
        replace(corner, compute_variant_score=True),
    ]
    axis = np.linspace(-0.25, 1.25, 13)
    queries = np.column_stack([np.repeat(axis, axis.size), np.tile(axis, axis.size)])
    for region in regions:
        np.testing.assert_array_equal(region.contains(queries), region.classify(queries).is_inside)
    np.testing.assert_array_equal(
        corner.contains(queries, include_bounding_box=False),
        corner.classify(queries, include_bounding_box=False).is_inside,
    )

    tiny = Box(np.zeros(2), np.full(2, 1e-300))
    far = np.array([[1e300, 0.0]])
    box_region = BoundingBoxRegion.fit(tiny, tiny.as_array(), np.ones(2, dtype=bool))
    with pytest.raises(ValueError, match="not finite"):
        box_region.classify(far)
    np.testing.assert_array_equal(box_region.contains(far), [False])


@pytest.mark.parametrize("region_type", [BoundingBoxRegion, ConvexHullRegion])
def test_defining_evidence_option_bounds_evidence_and_keeps_the_fit(
    region_type: type[BoundingBoxRegion] | type[ConvexHullRegion],
) -> None:
    """Check that the box and hull option keeps only defining rows and the same fitted region.

    Regression: ``keep_only_defining_evidence`` changes the default growth of the evidence, keeps
    rows that do not define the fit, or drops a row that the next fit needs.

    Parameters
    ----------
    region_type : type
        Box or hull region class under test.

    Notes
    -----
    Every update adds 50 rows of the unit square and labels inside the rows in the disk of
    radius 0.3 around the center. The new inside rows lie inside the earlier fit, so a mixed
    update restricts no earlier vertex or extremum that defines the fit. Without the option the
    evidence holds every distinct row. With the option it holds the rows that define the fit,
    and the measure stays that of the default within rounding.
    """
    rng = np.random.default_rng(5)
    bounds = Box(np.zeros(2), np.ones(2))
    start = np.array([[0.2, 0.5], [0.8, 0.5], [0.5, 0.2], [0.5, 0.8]])
    regions = [
        region_type.fit(bounds, start, np.ones(4, dtype=bool), keep_only_defining_evidence=flag)
        for flag in (False, True)
    ]
    for _ in range(5):
        rows = rng.uniform(0.0, 1.0, (50, 2))
        labels = np.linalg.norm(rows - 0.5, axis=1) < 0.3
        regions = [region.apply_trimming(rows, labels, ()) for region in regions]
    full, compact = regions
    assert full.definition is not None and compact.definition is not None
    assert full.definition.samples.shape[0] == 4 + 5 * 50
    assert compact.definition.samples.shape[0] < 30
    assert full.measure is not None and compact.measure is not None
    assert compact.measure == pytest.approx(full.measure, rel=1e-12)
