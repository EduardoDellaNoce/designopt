# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Concurrent subspace optimization (CSSO) with discipline response surfaces.

Martins and Lambe, Algorithm 2 and equations (7) and (8). Each outer iteration
samples the coupled model near the current design. A discipline fits its own
outputs to the inputs it received at equilibrium. Each local search can change
shared variables and variables owned by that discipline. It solves the feedback
equations with one exact discipline and fitted peers. All searches start at
the same design and use the same fitted models.

Exact analyses at the local solutions augment the samples. A system optimizer
then varies all free designs using only the refitted models. A separate exact
analysis checks the proposal. Term functions always use the supplied responses.

The method assumes deterministic analyses and locally smooth responses. It
can extrapolate beyond the sample region. The feedback equations can fail to
converge even when every training sample converged. A small final step with
accurate responses and feasible constraints does not certify stationarity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from designoptpy.core.arrays import FloatArray, as_samples

from .analysis import HistoryOptions, _analyze, _discrepancies
from .coordination import Session, Values, _tolerance
from .fitting import Fitter, Predictor, SurrogateOptions, fit_quadratic
from .problem import Discipline, Problem


@dataclass(frozen=True, slots=True)
class CSSO:
    """Choose the models and sample spacing for concurrent subspace optimization.

    Attributes
    ----------
    fitter : Fitter
        Map two training matrices to a batch predictor. Each call fits one discipline.
    step : float
        Positive finite initial spacing in units of each design scale.
        The sampler receives scaled designs. Fitters use physical inputs.
    surrogate : SurrogateOptions
        Sampling, competing fitters and prediction accuracy. The default uses
        axial and pairwise perturbations. A prediction miss halves the spacing.
    limit_search : bool
        Restrict each free design displacement to the current spacing. This
        reduces extrapolation but can exclude feasible points and slow progress.

    Raises
    ------
    TypeError, ValueError
        Invalid fitter or spacing.

    Notes
    -----
    Each step records the predicted cost, predicted outputs and largest absolute
    scaled prediction error. The model version identifies its training rows in
    the recorded decisions. The first fit in each sweep serves the local searches.
    A local proposal that matches a validation design becomes a training row.
    If no validation rows remain, the refit uses the primary fitter.
    """

    fitter: Fitter = fit_quadratic
    step: float = 0.25
    surrogate: SurrogateOptions = field(default_factory=SurrogateOptions)
    limit_search: bool = False

    def __post_init__(self) -> None:
        """Check model settings before sampling."""
        if not callable(self.fitter):
            raise TypeError("fitter must be callable.")
        if not isinstance(self.surrogate, SurrogateOptions):
            raise TypeError("surrogate must be SurrogateOptions.")
        if not isinstance(self.limit_search, bool):
            raise TypeError("limit_search must be a bool.")
        step = _tolerance(self.step, "step")
        if step == 0:
            raise ValueError("step must be positive.")
        object.__setattr__(self, "step", step)


def _fit(
    session: Session,
    method: CSSO,
    samples: list[FloatArray],
    validation: list[FloatArray],
    version: int,
) -> tuple[dict[Discipline, Predictor], FloatArray]:
    """Fit the same local column layout that the original discipline receives."""
    rows = np.stack(samples + validation)
    session.note("coupled samples", version=float(version), training=rows[: len(samples)])
    models: dict[Discipline, Predictor] = {}
    selected = []
    for d in session.problem.disciplines:
        inputs = rows[:, session.problem.input_columns(d)]
        responses = rows[:, session.problem.output_columns(d)]
        models[d], index = method.surrogate._select(
            session, d, version, method.fitter, inputs, responses, len(samples)
        )
        selected.append(index)
    return models, np.array(selected, dtype=float)


def _search(
    session: Session,
    models: dict[Discipline, Predictor],
    seed: FloatArray,
    exact: Discipline | None,
    move: float | None,
) -> tuple[FloatArray, FloatArray]:
    """Optimize one local block or the whole design with the selected model sources."""
    problem = session.problem
    active = session.lower < session.upper
    if exact is not None:
        allowed = np.concatenate((session.shared, session.local(exact)))
        active &= np.isin(np.arange(len(active)), allowed)
    guesses = {
        output: seed[np.asarray(problem.columns(output)) - problem.design_width]
        for output in problem.outputs
    }
    predictions = 0

    def response(p: Problem, d: Discipline, values: FloatArray) -> FloatArray:
        nonlocal predictions
        if d is exact:
            x, y = values[0, : p.design_width], values[0, p.design_width :]
            return session.response(d, x, y)[None, :]
        predictions += len(values)
        inputs = values[:, p.input_columns(d)]
        try:
            with np.errstate(over="raise", invalid="raise"):
                result = as_samples(models[d](inputs), name=d.name)
        except FloatingPointError:
            session.note(f"failed prediction:{d.name}", inputs=inputs)
            session.stop("analysis_failed")
        if result.shape != (len(values), len(p.output_columns(d))):
            raise ValueError(f"{d.name} predictor returned an incompatible shape.")
        return result

    def analysis(free: FloatArray) -> tuple[FloatArray, FloatArray]:
        x = session.x.copy()
        x[active] = free
        result = _analyze(
            problem,
            x,
            initial_couplings=guesses,
            options=session.options.analysis,
            history_options=HistoryOptions(retain_sweeps=False),
            evaluate=response,
        )
        if not result.converged[0]:
            session.note("failed approximation", design=x, scaled_error=result.scaled_error)
            session.stop("analysis_failed")
        return x, result.values[0, problem.design_width :]

    def evaluate(free: FloatArray) -> Values:
        return session.all_terms(*analysis(free))

    label = "system" if exact is None else f"local:{exact.name}"
    scales = problem.design_scales[active]
    lower, upper = session.lower[active], session.upper[active]
    if move is not None:
        with np.errstate(over="ignore"):
            lower = np.maximum(lower, session.x[active] - move * scales)
            upper = np.minimum(upper, session.x[active] + move * scales)
    optimum = session.minimize(
        label,
        session.x[active],
        lower,
        upper,
        evaluate,
        discipline=exact,
        scales=scales,
    )
    x, prediction = analysis(optimum)
    session.note(
        f"prediction:{label}",
        design=x,
        predicted_outputs=prediction,
        predicted_rows=float(predictions),
    )
    return x, prediction


def run(session: Session, method: CSSO) -> None:
    """Train on equilibria and verify each proposed system optimum."""
    free = session.lower < session.upper
    scales = session.problem.design_scales[free]
    spacing = method.step
    tolerance = method.surrogate.prediction_tolerance
    if tolerance is None:
        tolerance = session.tolerance
    for sweep in range(1, session.options.max_iterations + 1):
        stencil, count = method.surrogate._samples(
            session.x[free] / scales,
            session.lower[free] / scales,
            session.upper[free] / scales,
            spacing,
        )
        stencil = np.clip(stencil * scales, session.lower[free], session.upper[free])
        stencil[0] = session.x[free]
        if np.unique(stencil, axis=0).shape[0] != len(stencil):
            raise ValueError("The prescribed CSSO samples coincide at this numerical scale.")
        samples = []
        for point in stencil:
            x = session.x.copy()
            x[free] = point
            y = session.analyze(x, session.y)
            samples.append(np.concatenate((x, y)))
        samples, validation = samples[:count], samples[count:]
        seed = samples[0][session.problem.design_width :]
        models, _ = _fit(session, method, samples, validation, 2 * sweep - 1)

        # Keep the first set of models frozen throughout the independent searches.
        move = spacing if method.limit_search else None
        local_solutions = [
            _search(session, models, seed, d, move)[0] for d in session.problem.disciplines
        ]
        for proposal in local_solutions:
            outputs = session.analyze(proposal, seed)
            samples.append(np.concatenate((proposal, outputs)))
            validation = [
                row
                for row in validation
                if not np.array_equal(row[: session.problem.design_width], proposal)
            ]

        models, selected = _fit(session, method, samples, validation, 2 * sweep)
        proposal, predicted = _search(session, models, seed, None, move)
        estimate = session.all_terms(proposal, predicted)
        verified = session.analyze(proposal, seed)
        _, difference = _discrepancies(predicted[None, :], verified[None, :], session.scales)
        error = float(np.max(np.abs(difference)))
        change = float(np.max(np.abs(proposal - session.x) / session.problem.design_scales))
        next_step = spacing * method.surrogate.contraction if error > tolerance else spacing
        feasible = session.record(
            proposal,
            verified,
            design_step=change,
            predicted_outputs=predicted,
            predicted_cost=estimate.cost,
            prediction_error=error,
            version=float(2 * sweep),
            sample_count=float(len(samples)),
            validation_count=float(len(validation)),
            selected_fitters=selected,
            prediction_tolerance=tolerance,
            step=spacing,
            next_step=next_step,
        )
        if error <= tolerance and feasible and change <= session.options.step_tolerance:
            session.finish()
            return
        spacing = next_step
    session.finish("max_iterations")
