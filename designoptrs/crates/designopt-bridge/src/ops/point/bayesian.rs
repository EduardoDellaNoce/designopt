//! Native Gaussian-process Bayesian optimization with host sampling, acquisition, exploration, and stop callbacks.
//!
//! Behavior: `bayesian_optimization` binds a host objective, a finite `DesignBox`, and optional host
//! constraints to the native solver. The native Gaussian-process trainer and the native SQP
//! acquisition search always run; the host can replace the sampler, the acquisition, the exploration
//! schedule, and the stop decision. Fitted models reach the host as `BayesianSurrogate` objects with a
//! `predict` method.
//!
//! Theory: a custom acquisition needs the current model, but the native solver lends it only for one
//! call. The bridge therefore gives the host the model as the scope service
//! `point.surrogate_prediction`, which expires with the callback. Models that outlive a call (the
//! records and the result) are shared reference-counted values, so they become objects. The feasibility
//! model of a modeled-feasibility iteration shares its inequality models with the record, so it becomes a
//! `FeasibilityModel` object too; its `probability` method keeps one formula for the probability of
//! feasibility in the search and in a host redraw.

use super::support::*;
use crate::{
    Args, BridgeError, BridgeResult, CallContext, Class, Getter, Method, ObjectCell, ObjectRef,
    ParamKind as K, Registry, ScopeServices, Value,
};
use designopt_core::DesignBox;
use designopt_point::bayesian::{
    AcquisitionFunction, AcquisitionOptimizerOutput, BayesianAcquisitionKind, BayesianCallbacks,
    BayesianIteration, BayesianOptimizationResult, BayesianOptions, FeasibilityModel,
    GaussianBasis, GaussianKernel, SamplingPhase, SurrogateModel, UncertaintyKind,
    bayesian_optimization_with_callbacks,
};
use designopt_point::population::PopulationProblem;
use ndarray::{Array1, Array2, ArrayView2};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::rc::Rc;

impl FromValue for GaussianKernel {
    /// Read a kernel name under the choice-name rule of `designopt_core::choice_names`: `squared_exponential`,
    /// `exponential`, `matern32`, `matern52`, or `rational_quadratic`. An error lists these names.
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "kernel",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}
impl FromValue for GaussianBasis {
    /// Read a mean basis name under the choice-name rule of `designopt_core::choice_names`: `zero`, `constant`,
    /// `linear`, or `quadratic`. An error lists these names.
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "basis",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}
impl FromValue for UncertaintyKind {
    /// Read an uncertainty name under the choice-name rule of `designopt_core::choice_names`: `response` or
    /// `latent`. An error lists these names.
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "uncertainty_kind",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}
value_name!(UncertaintyKind, BayesianAcquisitionKind);
// The record omits `evaluation_ledger`: the bridge call owns the run ledger.
option_record!(BayesianOptions, "bayesian" { max_iterations, initial_evaluations, trial_batch_size,
    evaluate_from_batch, initial_exploration, objective_threshold, constraint_tolerance,
    allow_repeated_evaluations, use_surrogate_constraints, kernel, basis, rational_quadratic_alpha,
    kernel_length_scale, signal_variance, noise, fit_hyperparameters,
    noise_standard_deviation_lower_bound, hyperparameter_max_iterations, acquisition_max_iterations,
    max_training_samples, reevaluate_final_candidate, retain_surrogates, retain_trial_points,
    history_stride, history_limit, max_evaluations, modeled_feasibility, max_model_fits,
    max_acquisition_rows, warm_start_hyperparameters });

/// A fitted model of a run, shared with the native records.
struct BayesianSurrogate(Rc<dyn SurrogateModel>);

impl ToValue for Rc<dyn SurrogateModel> {
    /// Share the fitted model as a `BayesianSurrogate` object. No model data is copied.
    fn value(&self) -> Value {
        Value::Object(ObjectCell::new(
            "BayesianSurrogate",
            BayesianSurrogate(Rc::clone(self)),
        ))
    }
}

impl ToValue for FeasibilityModel {
    /// Share the feasibility model of one iteration as a `FeasibilityModel` object.
    ///
    /// The object shares the inequality models with the record; only the tolerances are copied. Its
    /// `probability` method gives the probability of feasibility with the native formula, so a host that
    /// redraws a score uses the same values as the search.
    fn value(&self) -> Value {
        Value::Object(ObjectCell::new("FeasibilityModel", self.clone()))
    }
}
value_record!(AcquisitionOptimizerOutput {
    design,
    negative_acquisition,
    converged,
    termination,
    iterations,
    acquisition_evaluations
});
value_record!(BayesianIteration {
    iteration,
    point,
    objective_value,
    exploration,
    trial_points,
    candidate_points,
    predicted_improvement,
    acquisition_optimizer_outputs,
    evaluated_points,
    evaluated_objectives,
    surrogate,
    previous_surrogate,
    previous_best_value,
    evaluation_offset,
    acquisition_uncertainty_kind,
    training_sample_count,
    acquisition_kind,
    predicted_feasibility,
    previous_feasibility_model
});
value_record!(BayesianOptimizationResult {
    point,
    objective_value,
    initial_point,
    initial_objective_value,
    status,
    solver_status,
    success,
    useful_completion,
    feasible,
    constraint_violation,
    message,
    n_iterations,
    counts,
    elapsed_seconds,
    history,
    evaluated_points,
    evaluated_objectives,
    evaluated_constraints,
    constraint_tolerances,
    selected_observation_index,
    surrogate,
    initial_surrogate,
    initial_points,
    objective_threshold,
    constraint_tolerance,
    training_sample_count,
    final_reevaluated,
    initial_rng_state,
    model_fits,
    acquisition_rows
});

/// Predict with one model: a design matrix, or `{points, uncertainty_kind}`.
///
/// Input: a real matrix with one design per row (response uncertainty, the default of the native
/// `predict` callers), or a record with the matrix and `uncertainty_kind` (`response` or `latent`).
/// Output: `{mean, standard_deviation, uncertainty_kind}` with one entry per row. Errors: a wrong
/// kind, an unknown key or name, and the native prediction errors.
fn predict(model: &dyn SurrogateModel, input: &Value) -> BridgeResult<Value> {
    let (points, kind) = match input {
        Value::Record(_) => {
            Args::options(
                input,
                "surrogate prediction",
                &["points", "uncertainty_kind"],
            )?;
            let kind = input
                .field("uncertainty_kind")?
                .map(UncertaintyKind::read)
                .transpose()?
                .unwrap_or_default();
            (Array2::read(field(input, "points")?)?, kind)
        }
        _ => (Array2::read(input)?, UncertaintyKind::default()),
    };
    let prediction = model.predict(points.view(), kind)?;
    Ok(Value::Record(vec![
        ("mean".into(), prediction.mean().value()),
        (
            "standard_deviation".into(),
            prediction.standard_deviation().value(),
        ),
        (
            "uncertainty_kind".into(),
            prediction.uncertainty_kind().value(),
        ),
    ]))
}

/// The scope service `point.surrogate_prediction` of a custom acquisition: the model of this call.
struct PredictionServices<'m> {
    model: &'m dyn SurrogateModel,
}
impl ScopeServices for PredictionServices<'_> {
    /// Answer `point.surrogate_prediction` with the prediction record of `predict`.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        if service != "point.surrogate_prediction" {
            return Err(BridgeError::invalid(format!(
                "unknown Bayesian acquisition service: {service}"
            )));
        }
        predict(self.model, args)
    }
}

/// Predict with a retained `BayesianSurrogate` object.
fn surrogate_predict(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let input = match args.optional("uncertainty_kind") {
        Some(kind) => Value::Record(vec![
            ("points".into(), args.required("points")?.clone()),
            ("uncertainty_kind".into(), kind.clone()),
        ]),
        None => args.required("points")?.clone(),
    };
    object.with::<BayesianSurrogate, _>(|model| predict(model.0.as_ref(), &input))
}

/// Return the probability of feasibility of design rows with a retained `FeasibilityModel` object.
///
/// Input: `points`, a real matrix with one design per row. Output: one value in `[0, 1]` per row, the
/// product over the inequality columns of `Phi((t_j - mu_j) / sigma_j)` with the latent prediction of each
/// column model (the indicator `mu_j <= t_j` for a zero deviation). It is the formula of the search, so the
/// values at the candidates equal `predicted_feasibility` of the iteration record. Errors: a wrong kind and
/// the native prediction errors.
fn feasibility_probability(
    object: &ObjectRef,
    args: &Args,
    _: &mut CallContext,
) -> BridgeResult<Value> {
    let points = Array2::<f64>::read(args.required("points")?)?;
    object.with::<FeasibilityModel, _>(|model| Ok(model.probability(points.view())?.value()))
}
object_getter!(
    feasibility_inequality_models,
    FeasibilityModel,
    inequality_models
);
object_getter!(feasibility_tolerances, FeasibilityModel, tolerances);

/// Run native Bayesian optimization with the optional host collaborators of the call.
fn optimize(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let objective = args.callback("objective")?;
    let domain: DesignBox = design_box(args.required("bounds")?)?;
    let options = options::<BayesianOptions>(args)?;
    let initial = optional::<Array2<f64>>(args, "initial_design")?;
    let callbacks = Callbacks::new(context);
    let rows = vectorized(args)?;
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: rows,
    };
    let constraint = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?;
    let mut residual = constraint.map(|callback| HostConstraints {
        callbacks: &callbacks,
        callback,
        vectorized: rows,
    });
    let mut nonlinear = if let Some(residual) = residual.as_mut() {
        Some(super::constrained::nonlinear_constraints(args, residual)?)
    } else {
        super::constrained::reject_unused_tolerances(args)?;
        None
    };
    let mut problem = PopulationProblem::new(&mut scalar, &domain);
    problem.constraints = nonlinear.as_mut();

    let sampling = args
        .optional("sampling_function")
        .map(Value::as_callback)
        .transpose()?;
    let exploration = args
        .optional("exploration_update")
        .map(Value::as_callback)
        .transpose()?;
    let stop = args
        .optional("stop_callback")
        .map(Value::as_callback)
        .transpose()?;
    let acquisition = args.optional("acquisition_function");
    let custom_acquisition = match acquisition {
        Some(Value::Callback(callback)) => Some(callback),
        _ => None,
    };
    let built_in = match acquisition {
        None => Some(AcquisitionFunction::ExpectedImprovement),
        Some(Value::Callback(_)) => None,
        Some(value) => Some(match value.as_text()? {
            "expected_improvement" => AcquisitionFunction::ExpectedImprovement,
            "probability_of_improvement" => AcquisitionFunction::ProbabilityOfImprovement,
            name => {
                return Err(BridgeError::invalid(format!(
                    "acquisition_function must be expected_improvement, probability_of_improvement, or a callback, not {name}"
                )));
            }
        }),
    };

    // Sampler: [lower, upper, count, seed, phase] -> (count, dimension) rows inside the box.
    let mut sampler =
        |bounds: &DesignBox, count: usize, rng: &mut dyn RngCore, phase: SamplingPhase| {
            callbacks.call::<Array2<f64>>(
                sampling.expect("supplied sampler"),
                vec![
                    bounds.lower().value(),
                    bounds.upper().value(),
                    count.value(),
                    rng.next_u64().value(),
                    phase.as_str().value(),
                ],
                None,
            )
        };
    // Acquisition: [designs, current_best, exploration] -> one nonnegative score per row; the model
    // answers point.surrogate_prediction during the call.
    // The bridge answers predictions only during the call, so it borrows the shared model.
    let mut scores = |points: ArrayView2<'_, f64>,
                      model: &Rc<dyn SurrogateModel>,
                      current_best: f64,
                      offset: f64| {
        let mut services = PredictionServices {
            model: model.as_ref(),
        };
        callbacks.call::<Array1<f64>>(
            custom_acquisition.expect("supplied acquisition"),
            vec![points.value(), current_best.value(), offset.value()],
            Some(&mut services),
        )
    };
    // Exploration: [initial, current, iteration] -> next offset, from iteration 2.
    let mut schedule = |initial: f64, current: f64, iteration: usize| {
        callbacks.call::<f64>(
            exploration.expect("supplied exploration update"),
            vec![initial.value(), current.value(), iteration.value()],
            None,
        )
    };
    // Stop: [iteration record] -> true to stop with `stopped`.
    let mut observer = |record: &BayesianIteration| {
        callbacks.observe(stop.expect("supplied stop"), record.value())
    };
    let mut hooks = BayesianCallbacks {
        sampling_function: sampling
            .map(|_| &mut sampler as &mut designopt_point::bayesian::BayesianSampler<'_>),
        acquisition_function: match built_in {
            Some(function) => function,
            None => AcquisitionFunction::Custom(&mut scores),
        },
        acquisition_optimizer: None,
        exploration_update: exploration
            .map(|_| &mut schedule as &mut designopt_point::bayesian::ExplorationUpdate<'_>),
        model_trainer: None,
        stop_callback: stop
            .map(|_| &mut observer as &mut designopt_point::bayesian::BayesianStopCallback<'_>),
    };
    let mut rng = ChaCha8Rng::seed_from_u64(optional(args, "seed")?.unwrap_or(0));
    let result = bayesian_optimization_with_callbacks(
        &mut problem,
        initial.as_ref().map(|rows| rows.view()),
        &mut rng,
        &options,
        &mut hooks,
    );
    Ok(callbacks.finish(result)?.value())
}

/// Register the Bayesian workflow and its model class.
pub(super) fn register(registry: &mut Registry) {
    registry
        .register_class(Class {
            name: "BayesianSurrogate",
            doc: "Fitted Gaussian-process model of a Bayesian optimization run, shared with its records. Factory-only: results and iteration records hold it.",
            constructor: None,
            methods: const {
                &[Method {
                    name: "predict",
                    doc: "Return {mean, standard_deviation, uncertainty_kind} with one entry per design row. uncertainty_kind is response (default; with observation noise) or latent (noise-free, as the built-in acquisitions use).",
                    params: const {
                        &[
                            p("points", K::RealArray),
                            k("uncertainty_kind", K::Any, "response"),
                        ]
                    },
                    run: surrogate_predict,
                }]
            },
            getters: &[] as &[Getter],
        })
        .expect("unique BayesianSurrogate class");
    registry
        .register_class(Class {
            name: "FeasibilityModel",
            doc: "Probability of feasibility of one modeled-feasibility iteration: one fitted model per inequality column and the column tolerances. Factory-only: the previous_feasibility_model of an iteration record holds it. The columns are assumed conditionally independent; the probability guides the search and does not certify feasibility.",
            constructor: None,
            methods: const {
                &[Method {
                    name: "probability",
                    doc: "Return the probability of feasibility of each design row, in [0, 1]: the product over the columns of Phi((t_j - mu_j) / sigma_j) with the latent prediction of each column model, and the indicator mu_j <= t_j for a zero deviation. At the candidates of the iteration it equals predicted_feasibility.",
                    params: const { &[p("points", K::RealArray)] },
                    run: feasibility_probability,
                }]
            },
            getters: const {
                &[
                    Getter {
                        name: "inequality_models",
                        doc: "The fitted inequality models in column order, as shared BayesianSurrogate objects.",
                        get: feasibility_inequality_models,
                    },
                    Getter {
                        name: "tolerances",
                        doc: "Copied finite nonnegative tolerance of each column: a residual r is feasible when r <= tolerance.",
                        get: feasibility_tolerances,
                    },
                ]
            },
        })
        .expect("unique FeasibilityModel class");
    add(
        registry,
        "bayesian_optimization",
        const {
            &[
                p("objective", K::Callback),
                p("bounds", K::Object),
                k("initial_design", K::Any, "None"),
                k("options", K::Any, "None"),
                k("seed", K::UInt, "0"),
                k("vectorized", K::Bool, "False"),
                k("constraints", K::Any, "None"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
                k("sampling_function", K::Any, "None"),
                k("acquisition_function", K::Any, "expected_improvement"),
                k("exploration_update", K::Any, "None"),
                k("stop_callback", K::Any, "None"),
            ]
        },
        "Minimize an expensive objective on a finite DesignBox with Gaussian-process Bayesian optimization: evaluate initial_design (zero or more rows, at most initial_evaluations) plus sampled rows, then per iteration sample trial starts, run the native SQP acquisition search from each, and evaluate the best new candidates. The native Gaussian-process trainer fits every model. options are the BayesianOptions fields (defaults: max_iterations 30, initial_evaluations 10, trial_batch_size 100, evaluate_from_batch 1, initial_exploration 0.2, objective_threshold -inf, kernel squared_exponential, basis constant, max_evaluations None, ...; no evaluation_ledger). Constraints (ConstraintResiduals replies, tolerances, nonfinite_policy error) decide feasibility with actual residuals; reject is an input error. Host collaborators: sampling_function(lower, upper, count, seed, phase) -> rows (phase initial or trial); acquisition_function expected_improvement (default), probability_of_improvement, or a callback (designs, current_best, exploration) -> one finite nonnegative score per row, larger preferred, whose scope service point.surrogate_prediction(points or {points, uncertainty_kind}) -> {mean, standard_deviation, uncertainty_kind} queries the model fitted before this acquisition; exploration_update(initial, current, iteration) -> next offset, called from iteration 2 (default: halving); stop_callback(iteration record) -> True stops with stopped. Success requires a feasible objective-threshold stop; useful_completion also accepts a finite feasible incumbent at the iteration limit. Models are BayesianSurrogate objects (None when retain_surrogates is false). Study options: modeled_feasibility (default false; needs inequality constraints without equality rows and excludes use_surrogate_constraints) fits one model per inequality column at the start of each iteration and searches the acquisition times PF (PF alone before a feasible observation exists), where PF is the probability of feasibility, without constraint queries; actual residuals still decide the incumbent. max_model_fits and max_acquisition_rows (positive or None, default None) are work budgets of the surrogate, independent of max_evaluations; they stop the run with the statuses max_model_fits and max_acquisition_rows, which are neither successes nor useful completions. warm_start_hyperparameters (default false; needs fit_hyperparameters) starts each refit at the previous fitted values of the same response, so the likelihood search usually needs fewer evaluations, but models, selected designs, and counts can change. Records report acquisition_kind (acquisition, feasibility_weighted, or feasibility: the score in predicted_improvement), predicted_feasibility (PF of each candidate, None without modeled feasibility), and previous_feasibility_model (a FeasibilityModel object whose probability(points) redraws PF; None unless retain_surrogates and modeled_feasibility). Results report model_fits and acquisition_rows. Native seeds do not reproduce NumPy samples.",
        optimize,
    );
}
