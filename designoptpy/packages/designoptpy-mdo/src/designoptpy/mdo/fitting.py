# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fit batch response models for multidisciplinary design optimization (MDO).

A fitter receives paired input and response matrices. It returns a predictor
that preserves row order and output width. Each fit must return an independent
model. A local search may need several models at the same time.

The built-in polynomials use linear least squares after centering and scaling
the inputs. At equilibrium, some inputs can depend on others. For example, two
disciplines can both respond linearly to a single design variable. In that case,
the samples cannot identify the response away from equilibrium. The fit uses
minimum-norm coefficients in the scaled basis. Even a small training error
cannot replace an independent evaluation at the proposed design.

With competing fitters, separate validation samples probe the interior
between the center and each training point. Each candidate learns from
the same training pairs. The smallest maximum scaled validation error
wins for each discipline. This local comparison cannot estimate errors
outside the sampling region. The original model checks the final proposal.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, Self

import numpy as np

from designoptpy.core.arrays import FloatArray, as_float_array, as_samples

from .analysis import _discrepancies
from .coordination import Session, _tolerance
from .problem import Discipline

type Predictor = Callable[[FloatArray], FloatArray]
type Fitter = Callable[[FloatArray, FloatArray], Predictor]
type Sampler = Callable[[FloatArray, FloatArray, FloatArray, float], FloatArray]


def _polynomial(x: FloatArray, y: FloatArray, *, quadratic: bool) -> Predictor:
    x = as_samples(x, name="training inputs")
    y = as_samples(y, name="training responses")
    if len(x) != len(y) or not y.size:
        raise ValueError("Supply at least one training pair and one response column.")
    center = x[0].copy()
    spread = np.max(np.abs(x - center), axis=0)
    spread[spread == 0] = 1.0
    i, j = np.triu_indices(x.shape[1]) if quadratic else ([], [])

    def basis(values: FloatArray) -> FloatArray:
        if values.shape[1] != len(center):
            raise ValueError("Prediction input width differs from training input width.")
        z = (values - center) / spread
        return np.column_stack((np.ones(len(z)), z, z[:, i] * z[:, j]))

    # Truncate weak directions so that solver noise in a dependent column
    # does not become an arbitrarily large off-sample derivative.
    coefficients = np.linalg.lstsq(basis(x), y, rcond=np.sqrt(np.finfo(float).eps))[0]

    def predict(values: FloatArray) -> FloatArray:
        return basis(as_samples(values, name="query inputs")) @ coefficients

    return predict


def fit_linear(x: FloatArray, y: FloatArray) -> Predictor:
    """Fit an affine response surface with one intercept per output.

    Parameters
    ----------
    x, y : FloatArray
        Finite training matrices with the same positive row count.

    Returns
    -------
    Predictor
        Map new input rows to response rows.

    Raises
    ------
    ValueError
        Training data are missing, nonfinite or incompatible.
    """
    return _polynomial(x, y, quadratic=False)


def fit_quadratic(x: FloatArray, y: FloatArray) -> Predictor:
    """Fit a full quadratic response surface, including pairwise interactions.

    Parameters
    ----------
    x, y : FloatArray
        Finite training matrices with the same positive row count.

    Returns
    -------
    Predictor
        Map new input rows to response rows.

    Raises
    ------
    ValueError
        Training data are missing, nonfinite or incompatible.
    """
    return _polynomial(x, y, quadratic=True)


class _Prediction(Protocol):
    @property
    def mean(self) -> FloatArray: ...


class _Trainable(Protocol):
    def fit(self, x: FloatArray, y: FloatArray, /) -> Self: ...

    def predict(self, x: FloatArray, /) -> _Prediction: ...


def surrogate_fitter(factory: Callable[[], _Trainable]) -> Fitter:
    """Adapt a model with a fit method and a prediction mean.

    For example, pass a LinearSurrogate class from designoptpy.surrogate
    as the factory. The adapter needs only the supplied factory.

    Parameters
    ----------
    factory : callable
        Create a new model with fit(x, y) and predict(x).mean.

    Returns
    -------
    Fitter
        Build an independent model for each pair of training matrices.

    Raises
    ------
    TypeError
        The factory is not callable.
    """
    if not callable(factory):
        raise TypeError("factory must create a trainable model.")

    def fit(x: FloatArray, y: FloatArray) -> Predictor:
        model = factory().fit(x, y)
        return lambda values: model.predict(values).mean

    # A recorded run should identify the selected model, even without the factory.
    module = getattr(factory, "__module__", type(factory).__module__)
    name = getattr(factory, "__qualname__", type(factory).__qualname__)
    fit.__qualname__ = f"surrogate_fitter({module}.{name})"
    return fit


def sample_stencil(
    center: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    step: float,
    *,
    quadratic: bool = True,
) -> FloatArray:
    """Build a bounded sample set for a linear or quadratic model.

    Parameters
    ----------
    center, lower, upper : FloatArray
        Equal-width vectors. Each finite center value lies in a nonempty
        interval of positive width. Pass only free coordinates.
    step : float
        Positive finite displacement in each coordinate.
    quadratic : bool
        Include a second axial point and each pair of axial displacements.

    Returns
    -------
    FloatArray
        Center first, followed by axial points and any two-coordinate points.

    Raises
    ------
    ValueError
        Invalid bounds or step, or a perturbation cannot be represented.
    """
    center = as_float_array(center, name="center", ndim=1)
    if (
        lower.shape != center.shape
        or upper.shape != center.shape
        or not np.isfinite(center).all()
        or not np.all((lower <= center) & (center <= upper) & (lower < upper))
        or not np.isfinite(step)
        or step <= 0
    ):
        raise ValueError("Require a bounded center, free coordinates and a positive finite step.")
    # Prefer the longer side. At a boundary, split the available interval.
    right, left = upper - center, center - lower
    direction = np.where(right >= left, 1.0, -1.0)
    distance = np.minimum(np.maximum(right, left), step)
    first = np.clip(center + direction * distance, lower, upper)
    points = [center]
    for i in range(len(center)):
        point = center.copy()
        point[i] = first[i]
        points.append(point)
    if quadratic:
        second = np.where(
            np.minimum(right, left) >= distance / 2,
            center - direction * np.minimum(np.minimum(right, left), distance),
            center + direction * (distance / 2),
        )
        second = np.clip(second, lower, upper)
        if np.any((second == first) | (second == center)):
            raise ValueError("Cannot represent a second axial sample in the given interval.")
        for i in range(len(center)):
            point = center.copy()
            point[i] = second[i]
            points.append(point)
            for j in range(i):
                pair = center.copy()
                pair[[i, j]] = first[[i, j]]
                points.append(pair)
    samples = np.stack(points)
    if np.any(first == center) or not np.isfinite(samples).all():
        raise ValueError("Cannot represent a finite axial sample in the given interval.")
    return samples


@dataclass(frozen=True, slots=True)
class SurrogateOptions:
    """Choose sampling, model selection and refinement for a surrogate search.

    Validation uses extra original model evaluations. The first candidate
    wins a tie. With no free sampling coordinates only the primary fitter runs.
    The validation error ranks candidates. The proposal error controls refinement.

    Attributes
    ----------
    sampler : Sampler
        Receives center, lower bounds, upper bounds and positive step.
        Return distinct bounded rows with the center first. Coordinates are
        free designs in concurrent subspace optimization and normalized
        local parameters in bi-level integrated system synthesis 2000.
    alternatives : tuple of Fitter
        Additional fitters after the method's fitter. Empty skips validation.
        Each validation decision records the candidate errors and the selected
        zero-based index. Step indices follow discipline order.
    prediction_tolerance : float or None
        Maximum absolute scaled response error at the proposal. Nonnegative
        and finite. None uses the coordination tolerance. A larger value may
        save sweeps at the cost of prediction accuracy. Original feasibility
        and step tests still apply.
    contraction : float
        Factor in (0, 1) applied to the sampling step or radius after a miss.

    Raises
    ------
    TypeError, ValueError
        A callback is invalid or a numerical control lies outside its domain.
    """

    sampler: Sampler = sample_stencil
    alternatives: tuple[Fitter, ...] = ()
    prediction_tolerance: float | None = None
    contraction: float = 0.5

    def __post_init__(self) -> None:
        """Validate callbacks and freeze the fitter order."""
        candidates = tuple(self.alternatives)
        if not callable(self.sampler) or not all(callable(f) for f in candidates):
            raise TypeError("The sampler and all fitters must be callable.")
        object.__setattr__(self, "alternatives", candidates)
        factor = _tolerance(self.contraction, "contraction")
        if not 0 < factor < 1:
            raise ValueError("contraction must lie between zero and one, exclusive.")
        object.__setattr__(self, "contraction", factor)
        if self.prediction_tolerance is not None:
            value = _tolerance(self.prediction_tolerance, "prediction_tolerance")
            object.__setattr__(self, "prediction_tolerance", value)

    def _samples(
        self, center: FloatArray, lower: FloatArray, upper: FloatArray, step: float
    ) -> tuple[FloatArray, int]:
        """Return the training rows followed by distinct interior validation rows."""
        rows = as_float_array(
            self.sampler(center.copy(), lower.copy(), upper.copy(), step),
            name="sample rows",
            ndim=2,
        )
        if not len(rows) or not np.array_equal(rows[0], center):
            raise ValueError("The sampler must return the center as its first row.")
        if not np.all(np.isfinite(rows) & (rows >= lower) & (rows <= upper)):
            raise ValueError("All sample rows must be finite and within bounds.")
        if len(np.unique(rows, axis=0)) != len(rows):
            raise ValueError("The sampler must return distinct rows.")
        if not self.alternatives or not center.size:
            return rows, len(rows)
        # A third avoids the midpoint already used by the one-sided stencil.
        probes = np.where(rows[1:] == center, center, rows[1:] / 3 + (center / 3) * 2)
        combined = np.vstack((rows, np.clip(probes, lower, upper)))
        _, first = np.unique(combined, axis=0, return_index=True)
        if len(first) == len(rows):
            raise ValueError("No distinct validation row. Change the sampling step or sampler.")
        return combined[np.sort(first)], len(rows)

    def _select(
        self,
        session: Session,
        discipline: Discipline,
        version: int,
        fitter: Fitter,
        inputs: FloatArray,
        responses: FloatArray,
        count: int,
    ) -> tuple[Predictor, int]:
        """Select one predictor on withheld exact rows in discipline coordinates."""
        if count == len(inputs):
            return fitter(inputs, responses), 0
        scales = session.scales[session.outputs(discipline)]
        models: list[Predictor] = []
        errors: list[float] = []
        for fit in (fitter, *self.alternatives):
            model = fit(inputs[:count].copy(), responses[:count].copy())
            predicted = as_samples(model(inputs[count:].copy()), name="validation predictions")
            if predicted.shape != responses[count:].shape:
                raise ValueError("Return one finite prediction row per validation input.")
            _, scaled = _discrepancies(predicted, responses[count:], scales)
            models.append(model)
            errors.append(float(np.max(np.abs(scaled))))
        best = int(np.argmin(errors))
        if not np.isfinite(errors[best]):
            raise ValueError("No finite validation error. Check output scales.")
        session.note(
            f"validation:{discipline.name}",
            version=float(version),
            inputs=inputs[count:],
            responses=responses[count:],
            validation_errors=np.array(errors),
            selected_fitter=float(best),
        )
        return models[best], best
