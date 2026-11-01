//! Exact typed result records from the owning native/PyO3 conversion contract.
use super::*;

/// Copy native coordinate_result evidence without changing unavailable fields or numerical status.
pub(super) fn coordinate_result(value: GaussianLogParameter) -> BridgeResult<Record> {
    let mut result = Record::new();
    match value {
        GaussianLogParameter::LengthScale { coordinate } => {
            result.set_item("kind", "length_scale")?;
            result.set_item("coordinate", coordinate)?;
        }
        GaussianLogParameter::RationalQuadraticShape => {
            result.set_item("kind", "rational_quadratic_shape")?;
            result.set_item("coordinate", Value::None)?;
        }
        GaussianLogParameter::SignalStandardDeviation => {
            result.set_item("kind", "signal_standard_deviation")?;
            result.set_item("coordinate", Value::None)?;
        }
        GaussianLogParameter::NoiseStandardDeviationOffset => {
            result.set_item("kind", "noise_standard_deviation_offset")?;
            result.set_item("coordinate", Value::None)?;
        }
    }
    Ok(result)
}

/// Copy native problem_controls evidence without changing unavailable fields or numerical status.
pub(super) fn problem_controls(problem: &GaussianCovarianceProblem<'_>) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("initial", problem.initial.to_owned().to_value())?;
    result.set_item(
        "noise_standard_deviation_lower_bound",
        problem.noise_standard_deviation_lower_bound,
    )?;
    result.set_item("analytic_gradient", problem.analytic_gradient)?;
    let mut coordinates = List::new();
    for &coordinate in problem.coordinates {
        coordinates.append(coordinate_result(coordinate)?)?;
    }
    result.set_item("coordinates", coordinates)?;
    result.set_item("start_index", problem.start_index)?;
    result.set_item("start_count", problem.start_count)?;
    result.set_item("maximum_iterations", problem.maximum_iterations)?;
    result.set_item("step_tolerance", problem.step_tolerance)?;
    Ok(result)
}

/// Copy native solution_result evidence without changing unavailable fields or numerical status.
pub(super) fn solution_result(record: &GaussianCovarianceSolution) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item(
        "status",
        match record.status {
            GaussianOptimizerStatus::Converged => "converged",
            GaussianOptimizerStatus::LineSearchStopped => "line-search-stopped",
            GaussianOptimizerStatus::Nonconverged => "nonconverged",
        },
    )?;
    result.set_item(
        "log_parameters",
        record
            .log_parameters
            .as_ref()
            .map(|value| value.to_owned().to_value()),
    )?;
    result.set_item("reported_objective", record.reported_objective)?;
    result.set_item("reported_objective_calls", record.reported_objective_calls)?;
    result.set_item("iterations", record.iterations)?;
    result.set_item("message", &record.message)?;
    Ok(result)
}

/// Copy native diagnostics_result evidence without changing unavailable fields or numerical status.
pub(super) fn diagnostics_result(
    record: &GaussianCovarianceOptimizerDiagnostics,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("name", &record.name)?;
    let mut coordinates = List::new();
    for &coordinate in &record.coordinates {
        coordinates.append(coordinate_result(coordinate)?)?;
    }
    result.set_item("coordinates", coordinates)?;
    let mut trials = List::new();
    for record in &record.trials {
        let mut item = Record::new();
        item.set_item("start_index", record.start_index)?;
        item.set_item(
            "initial_log_parameters",
            record.initial_log_parameters.to_owned().to_value(),
        )?;
        item.set_item("solution", solution_result(&record.solution)?)?;
        item.set_item("actual_objective_calls", record.actual_objective_calls)?;
        item.set_item("actual_gradient_calls", record.actual_gradient_calls)?;
        item.set_item("accepted", record.accepted)?;
        item.set_item("recomputed_objective", record.recomputed_objective)?;
        item.set_item("numerical_rejection", &record.numerical_rejection)?;
        trials.append(item)?;
    }
    result.set_item("trials", trials)?;
    result.set_item("accepted_start", record.accepted_start)?;
    result.set_item("actual_optimizer_calls", record.actual_optimizer_calls)?;
    result.set_item("actual_objective_calls", record.actual_objective_calls)?;
    result.set_item("actual_gradient_calls", record.actual_gradient_calls)?;
    result.set_item("validated_candidates", record.validated_candidates)?;
    Ok(result)
}

/// Copy native fit_diagnostics evidence without changing unavailable fields or numerical status.
pub(in crate::ops::surrogate) fn fit_diagnostics(
    record: &designopt_surrogate::GaussianProcessFitDiagnostics,
) -> BridgeResult<Record> {
    let mut result = Record::new();
    result.set_item("accepted_rows", record.accepted_rows)?;
    result.set_item("discarded_rows", record.discarded_rows)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    let mut outputs = List::new();
    for record in &record.outputs {
        let mut item = Record::new();
        item.set_item("selected_kernel", evidence(&record.selected_kernel)?)?;
        item.set_item("selected_basis", evidence(&record.selected_basis)?)?;
        item.set_item("fitted_provenance", evidence(&record.fitted_provenance)?)?;
        item.set_item(
            "model_selection_fit_count",
            record.model_selection_fit_count,
        )?;
        let mut scores = List::new();
        for score in &record.model_selection_scores {
            let mut score_evidence = Record::new();
            score_evidence.set_item("kernel", evidence(&score.kernel)?)?;
            score_evidence.set_item("basis", evidence(&score.basis)?)?;
            score_evidence.set_item("loss", score.loss)?;
            score_evidence.set_item("failure", &score.failure)?;
            scores.append(score_evidence)?;
        }
        item.set_item("model_selection_scores", scores)?;
        item.set_item("used_fallback", record.used_fallback)?;
        item.set_item("primary_failure", &record.primary_failure)?;
        item.set_item(
            "primary_failure_kind",
            record.primary_failure_kind.map(|v| match v {
                designopt_surrogate::GaussianFitFailureKind::Numerical => "numerical",
                designopt_surrogate::GaussianFitFailureKind::Convergence => "convergence",
            }),
        )?;
        item.set_item(
            "primary_search_termination",
            record.primary_search_termination.map(termination),
        )?;
        item.set_item(
            "primary_likelihood_evaluations",
            record.primary_likelihood_evaluations,
        )?;
        item.set_item(
            "primary_covariance_optimizer",
            record
                .primary_covariance_optimizer
                .as_ref()
                .map(diagnostics_result)
                .transpose()?,
        )?;
        item.set_item("search_termination", termination(record.search_termination))?;
        item.set_item("likelihood_evaluations", record.likelihood_evaluations)?;
        item.set_item(
            "negative_log_marginal_likelihood",
            record.negative_log_marginal_likelihood,
        )?;
        item.set_item(
            "hyperparameters_at_bounds",
            record.hyperparameters_at_bounds,
        )?;
        item.set_item("objective_history", &record.objective_history)?;
        item.set_item(
            "covariance_optimizer",
            record
                .covariance_optimizer
                .as_ref()
                .map(diagnostics_result)
                .transpose()?,
        )?;
        item.set_item(
            "basis_coefficients",
            record.basis_coefficients.to_owned().to_value(),
        )?;
        item.set_item("basis_rank", record.basis_rank)?;
        item.set_item(
            "response_sample_standard_deviation",
            record.response_sample_standard_deviation,
        )?;
        item.set_item("elapsed_seconds", record.elapsed_seconds)?;
        outputs.append(item)?;
    }
    result.set_item("outputs", outputs)?;
    Ok(result)
}

/// Copy native termination evidence without changing unavailable fields or numerical status.
pub(super) fn termination(value: designopt_surrogate::HyperparameterTermination) -> &'static str {
    use designopt_surrogate::HyperparameterTermination as T;
    match value {
        T::Fixed => "fixed",
        T::StepTolerance => "step_tolerance",
        T::IterationLimit => "iteration-limit",
        T::NumericalFailure => "numerical_failure",
        T::OptimizerConverged => "optimizer_converged",
        T::OptimizerNonconvergence => "optimizer_nonconvergence",
    }
}
