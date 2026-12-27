//! Native scalar searches and counted custom line-search selections.

use super::support::*;
use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallbackRef, ParamKind as K, Registry, Value,
};
use designopt_point::line_search::*;
use designopt_point::{LineSearchIteration, LineSearchResult, Objective, PointBounds};
use ndarray::{Array1, ArrayView1};

option_record!(BrentOptions, "BrentOptions" { max_iterations, step_tolerance, retain_history });
evidence_record!(BrentSearchResult, accepted_evaluation);
option_record!(GoldenSectionOptions, "golden-section" { max_iterations, sectioning_relative_tolerance,
    initial_step, initial_step_relative_factor, bracketing_update_factor, retain_history });
option_record!(BacktrackingOptions, "Armijo" { initial_step, max_iterations,
    sufficient_decrease_fraction, step_contraction_factor, retain_history });
option_record!(StrongWolfeOptions, "strong Wolfe" { initial_step, max_iterations,
    sufficient_decrease_fraction, curvature_fraction, retain_history });
option_record!(ApproximateWolfeOptions, "approximate Wolfe" { initial_step, max_iterations,
    sufficient_decrease_fraction, curvature_fraction, retain_history, relative_value_tolerance });
evidence_record!(WolfeOptions);
value_name!(WolfeAcceptance);
value_record!(ScalarLineSearchResult {
    n_gradient_evaluations,
    wolfe_options,
    acceptance_condition,
    step_size,
    point,
    objective_value,
    best_objective_value,
    best_step_size,
    best_point,
    converged,
    budget_exhausted,
    accepted_trial,
    last_rejected_trial,
    accepted_evaluation,
    n_evaluations,
    history
});

impl FromValue for LineSearchOptions {
    /// Parse a policy record. Omitted kind selects the native golden-section controls.
    fn read(value: &Value) -> BridgeResult<Self> {
        let kind = value
            .field("kind")?
            .map(Value::as_text)
            .transpose()?
            .unwrap_or("golden-section");
        let entries = value
            .as_record()?
            .iter()
            .filter(|(name, _)| name != "kind")
            .cloned()
            .collect();
        let settings = Value::Record(entries);
        match designopt_core::choice!(
            kind,
            [
                "golden-section",
                "backtracking_search",
                "strong-wolfe-search",
                "approximate-wolfe-search"
            ]
        ) {
            Some("golden-section") => {
                Ok(Self::GoldenSection(GoldenSectionOptions::read(&settings)?))
            }
            Some("backtracking_search") => Ok(Self::Armijo(BacktrackingOptions::read(&settings)?)),
            Some("strong-wolfe-search") => {
                Ok(Self::StrongWolfe(StrongWolfeOptions::read(&settings)?))
            }
            Some("approximate-wolfe-search") => Ok(Self::ApproximateWolfe(
                ApproximateWolfeOptions::read(&settings)?,
            )),
            _ => Err(BridgeError::invalid(
                "line_search.kind must be golden-section, backtracking_search, strong-wolfe-search or approximate-wolfe-search",
            )),
        }
    }
}

/// Minimize on an interval that can include negative steps.
fn brent(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    standalone(args, context, Policy::Brent)
}
/// Run native golden-section search over the supplied nonnegative ray interval.
fn golden(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    standalone(args, context, Policy::Golden)
}
/// Run native Armijo backtracking with an optional directional derivative.
fn armijo(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    standalone(args, context, Policy::Armijo)
}
fn strong(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    standalone(args, context, Policy::Strong)
}
fn approximate(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    standalone(args, context, Policy::Approximate)
}
enum Policy {
    Brent,
    Golden,
    Armijo,
    Strong,
    Approximate,
}

/// Bind common standalone inputs. Native routines own all line mathematics and evaluations.
fn standalone(args: &Args, context: &mut CallContext, policy: Policy) -> BridgeResult<Value> {
    if let Some(options) = args.optional("options")
        && options.field("kind")?.is_some()
    {
        return Err(BridgeError::invalid(
            "standalone line-search options do not accept kind",
        ));
    }
    let start = Array1::read(args.required("starting_point")?)?;
    let direction = Array1::read(args.required("direction")?)?;
    let maximum = args.real("maximum_step")?;
    let domain = args.optional("bounds").map(bounds).transpose()?;
    let starting_value = optional::<f64>(args, "starting_value")?;
    let callbacks = std::rc::Rc::new(Callbacks::new(context));
    let objective = args.callback("objective")?;
    let mut scalar =
        |point: ArrayView1<'_, f64>| callbacks.call(objective, vec![point.value()], None);
    let gradient = if matches!(policy, Policy::Strong | Policy::Approximate) {
        Some(args.callback("trial_gradient")?)
    } else {
        None
    };
    let mut trial_gradient = |point: ArrayView1<'_, f64>| {
        callbacks.call::<Array1<f64>>(gradient.expect("Wolfe gradient"), vec![point.value()], None)
    };
    let constraint = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?;
    let evaluation = args.optional("evaluation");
    if constraint.is_none() {
        super::constrained::reject_unused_tolerances(args)?;
    }
    // With constraints or a merit policy, the search minimizes the merit of an objective evaluator and
    // keeps the decomposition record of the accepted design.
    let result = if constraint.is_some() || evaluation.is_some() {
        let merit_policy = super::merit::evaluation_options(evaluation, &callbacks)?;
        let mut residual = constraint.map(|callback| HostConstraints {
            callbacks: &callbacks,
            callback,
            vectorized: false,
        });
        let mut nonlinear = residual
            .as_mut()
            .map(|residual| super::constrained::nonlinear_constraints(args, residual))
            .transpose()?;
        let mut evaluator = designopt_point::merit::ObjectiveEvaluator::new(
            &mut scalar,
            nonlinear.as_mut(),
            merit_policy,
        )?;
        match policy {
            Policy::Brent => {
                let result = brent_search_with_evaluator(
                    &mut evaluator,
                    start.view(),
                    direction.view(),
                    maximum,
                    optional(args, "minimum_step")?.unwrap_or(0.0),
                    domain.as_ref(),
                    &options::<BrentOptions>(args)?,
                    starting_value,
                );
                return Ok(callbacks.finish(result)?.value());
            }
            Policy::Golden => golden_section_search_with_evaluator(
                &mut evaluator,
                start.view(),
                direction.view(),
                maximum,
                domain.as_ref(),
                &options::<GoldenSectionOptions>(args)?,
                starting_value,
            ),
            Policy::Armijo => backtracking_search_with_evaluator(
                &mut evaluator,
                start.view(),
                direction.view(),
                maximum,
                domain.as_ref(),
                optional(args, "directional_derivative")?,
                &options::<BacktrackingOptions>(args)?,
                starting_value,
            ),
            Policy::Strong => strong_wolfe_search_with_evaluator(
                &mut evaluator,
                start.view(),
                direction.view(),
                maximum,
                domain.as_ref(),
                &mut trial_gradient,
                optional(args, "directional_derivative")?,
                &options::<StrongWolfeOptions>(args)?,
                starting_value,
            ),
            Policy::Approximate => approximate_wolfe_search_with_evaluator(
                &mut evaluator,
                start.view(),
                direction.view(),
                maximum,
                domain.as_ref(),
                &mut trial_gradient,
                optional(args, "directional_derivative")?,
                &options::<ApproximateWolfeOptions>(args)?,
                starting_value,
            ),
        }
    } else {
        match policy {
            Policy::Brent => {
                let result = brent_search(
                    &mut scalar,
                    start.view(),
                    direction.view(),
                    maximum,
                    optional(args, "minimum_step")?.unwrap_or(0.0),
                    domain.as_ref(),
                    &options::<BrentOptions>(args)?,
                    starting_value,
                );
                return Ok(callbacks.finish(result)?.value());
            }
            Policy::Golden => golden_section_search(
                &mut scalar,
                start.view(),
                direction.view(),
                maximum,
                domain.as_ref(),
                &options::<GoldenSectionOptions>(args)?,
                starting_value,
            ),
            Policy::Armijo => backtracking_search(
                &mut scalar,
                start.view(),
                direction.view(),
                maximum,
                domain.as_ref(),
                optional(args, "directional_derivative")?,
                &options::<BacktrackingOptions>(args)?,
                starting_value,
            ),
            Policy::Strong => strong_wolfe_search(
                &mut scalar,
                start.view(),
                direction.view(),
                maximum,
                domain.as_ref(),
                &mut trial_gradient,
                optional(args, "directional_derivative")?,
                &options::<StrongWolfeOptions>(args)?,
                starting_value,
            ),
            Policy::Approximate => approximate_wolfe_search(
                &mut scalar,
                start.view(),
                direction.view(),
                maximum,
                domain.as_ref(),
                &mut trial_gradient,
                optional(args, "directional_derivative")?,
                &options::<ApproximateWolfeOptions>(args)?,
                starting_value,
            ),
        }
    };
    Ok(callbacks.finish(result)?.value())
}

/// Parse the returned selection. Successful counted probes supply the actual trial count.
fn selection(value: &Value, probes: usize) -> BridgeResult<LineSearchResult> {
    Args::options(
        value,
        "custom line-search result field",
        &["step_size", "converged", "n_trials", "iterations"],
    )?;
    if let Some(count) = value.field("n_trials")?
        && count.as_usize()? != probes
    {
        return Err(BridgeError::invalid(
            "custom n_trials must equal the actual number of successful native probes",
        ));
    }
    let mut iterations = vec![];
    if let Some(records) = value.field("iterations")? {
        for record in records.as_list()? {
            Args::options(
                record,
                "custom line-search trace field",
                &[
                    "iteration",
                    "phase",
                    "step_size",
                    "point",
                    "objective_value",
                    "working_interval",
                    "directional_derivative",
                ],
            )?;
            let label = field(record, "phase")?.as_text()?;
            if label.trim().is_empty() {
                return Err(BridgeError::invalid(
                    "custom line-search phase must be a nonempty label",
                ));
            }
            iterations.push(LineSearchIteration {
                iteration: field(record, "iteration")?.as_usize()?,
                phase: LineSearchPhase::Custom(label.into()),
                step_size: field(record, "step_size")?.as_real()?,
                point: Array1::read(field(record, "point")?)?,
                objective_value: record
                    .field("objective_value")?
                    .map(Option::<f64>::read)
                    .transpose()?
                    .flatten(),
                directional_derivative: record
                    .field("directional_derivative")?
                    .map(Option::<f64>::read)
                    .transpose()?
                    .flatten(),
                working_interval: <(f64, f64)>::read(field(record, "working_interval")?)?,
            });
        }
    }
    Ok(LineSearchResult {
        step_size: field(value, "step_size")?.as_real()?,
        converged: field(value, "converged")?.as_bool()?,
        n_trials: probes,
        iterations,
        ..Default::default()
    })
}

/// Invoke `(point, direction, maximum_step)` and expose counted `point.objective` probes.
/// Native enclosing solvers independently verify the returned multiplier and accepted observation.
pub(super) fn custom(
    callbacks: &Callbacks,
    callback: &CallbackRef,
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum: f64,
    domain: &PointBounds,
) -> designopt_core::Result<LineSearchResult> {
    let mut services = ScalarServices {
        objective,
        bounds: domain,
        successful: 0,
        failure: None,
    };
    let value = callbacks.call::<Value>(
        callback,
        vec![point.value(), direction.value(), maximum.value()],
        Some(&mut services),
    )?;
    if let Some(error) = services.failure {
        return Err(error);
    }
    match selection(&value, services.successful) {
        Ok(value) => Ok(value),
        Err(error) => callbacks.fail(error),
    }
}

/// Count objective and derivative requests for a smooth custom search.
struct SmoothProbes<'a> {
    trials: &'a mut dyn LineTrials,
    successful: usize,
    failure: Option<designopt_core::DesignOptError>,
}
impl crate::ScopeServices for SmoothProbes<'_> {
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        if self.failure.is_some() {
            return Ok(Value::None);
        }
        if service == "point.starting_value" {
            return Ok(self.trials.starting_value().value());
        }
        if service == "point.directional_derivative" {
            return Ok(self.trials.directional_derivative().value());
        }
        let point = Array1::read(args)?;
        if !self.trials.bounds().contains(point.view()) {
            return Err(BridgeError::invalid(
                "counted callback probes must be finite box-feasible vectors",
            ));
        }
        let result = match service {
            "point.objective" => self.trials.evaluate(point.view()).map(|value| {
                self.successful += 1;
                value.value()
            }),
            "point.trial_gradient" => self.trials.trial_gradient(point.view()).map(|g| g.value()),
            _ => {
                return Err(BridgeError::invalid(format!(
                    "unknown smooth line service: {service}"
                )));
            }
        };
        match result {
            Ok(value) => Ok(value),
            Err(error) => {
                self.failure = Some(error);
                Ok(Value::None)
            }
        }
    }
}

pub(super) fn custom_smooth(
    callbacks: &Callbacks,
    callback: &CallbackRef,
    trials: &mut dyn LineTrials,
    point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum: f64,
) -> designopt_core::Result<LineSearchResult> {
    let mut probes = SmoothProbes {
        trials,
        successful: 0,
        failure: None,
    };
    let value = callbacks.call::<Value>(
        callback,
        vec![point.value(), direction.value(), maximum.value()],
        Some(&mut probes),
    )?;
    if let Some(error) = probes.failure {
        return Err(error);
    }
    match selection(&value, probes.successful) {
        Ok(value) => Ok(value),
        Err(error) => callbacks.fail(error),
    }
}

/// Expand to the shared documentation of the evaluator form of both standalone searches.
macro_rules! evaluator_doc {
    () => {
        "With constraints (ConstraintResiduals replies, physical tolerances, and nonfinite_policy error or reject, as in optimize_constrained) or evaluation (an EvaluationOptions merit record; default: the raw objective), the search minimizes the merit of an objective evaluator: every trial is one evaluator row, so the penalties and the barrier run for every trial, and accepted_evaluation holds the decomposition record of the accepted design. A +inf trial merit (barrier boundary, saturated penalty, or rejected design) stays +inf and is rejected at any finite merit. Tolerances without constraints fail."
    };
}

/// Register standalone search contracts. Custom search is an optimize callback.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "brent_search",
        const {
            &[
                p("objective", K::Callback),
                p("starting_point", K::RealArray),
                p("direction", K::RealArray),
                p("maximum_step", K::Real),
                k("minimum_step", K::Real, "0.0"),
                k("options", K::Any, "None"),
                k("starting_value", K::Any, "None"),
                k("bounds", K::Any, "None"),
                k("constraints", K::Any, "None"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
                k("evaluation", K::Any, "None"),
            ]
        },
        concat!(
            "Minimize on a unimodal line. The step interval must contain zero and have finite width after clipping to bounds. Options are max_iterations (100), step_tolerance (1e-10) and retain_history (true). The converged flag records strict decrease. The interval_converged flag describes final_interval. ",
            evaluator_doc!()
        ),
        brent,
    );
    add(
        registry,
        "golden_section_search",
        const {
            &[
                p("objective", K::Callback),
                p("starting_point", K::RealArray),
                p("direction", K::RealArray),
                p("maximum_step", K::Real),
                k("options", K::Any, "None"),
                k("starting_value", K::Any, "None"),
                k("bounds", K::Any, "None"),
                k("constraints", K::Any, "None"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
                k("evaluation", K::Any, "None"),
            ]
        },
        concat!(
            "Native golden-section search on a nonnegative ray. Return selected and best evaluated points, optional values, counts, and phase history. Unimodality is assumed for interval reduction.",
            " ",
            evaluator_doc!()
        ),
        golden,
    );
    add(
        registry,
        "backtracking_search",
        const {
            &[
                p("objective", K::Callback),
                p("starting_point", K::RealArray),
                p("direction", K::RealArray),
                p("maximum_step", K::Real),
                k("directional_derivative", K::Any, "None"),
                k("options", K::Any, "None"),
                k("starting_value", K::Any, "None"),
                k("bounds", K::Any, "None"),
                k("constraints", K::Any, "None"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
                k("evaluation", K::Any, "None"),
            ]
        },
        concat!(
            "Native Armijo sufficient-decrease search. Optional finite directional derivative avoids native derivative probes. Zero step means no usable tested step passed.",
            " ",
            evaluator_doc!(),
            " A +inf merit at a finite-difference probe of an omitted derivative is an evaluation error, because the slope is undefined there."
        ),
        armijo,
    );
    const WOLFE_PARAMS: &[crate::Param] = const {
        &[
            p("objective", K::Callback),
            p("starting_point", K::RealArray),
            p("direction", K::RealArray),
            p("maximum_step", K::Real),
            crate::Param {
                keyword_only: true,
                ..p("trial_gradient", K::Callback)
            },
            k("directional_derivative", K::Any, "None"),
            k("options", K::Any, "None"),
            k("starting_value", K::Any, "None"),
            k("bounds", K::Any, "None"),
            k("constraints", K::Any, "None"),
            k("inequality_tolerances", K::Any, "None"),
            k("equality_tolerances", K::Any, "None"),
            k("nonfinite_policy", K::Text, "error"),
            k("evaluation", K::Any, "None"),
        ]
    };
    add(
        registry,
        "strong_wolfe_search",
        WOLFE_PARAMS,
        concat!(
            "Moré-Thuente line search. Supply trial_gradient(point) for the scalar being searched. Options are sufficient_decrease_fraction, curvature_fraction, initial_step, max_iterations and retain_history. Return counts, trial slopes and the accepting condition. ",
            evaluator_doc!()
        ),
        strong,
    );
    add(
        registry,
        "approximate_wolfe_search",
        WOLFE_PARAMS,
        concat!(
            "Hager-Zhang double secant search. Inputs follow strong_wolfe_search. The additional relative_value_tolerance allows small increases near a minimum. ",
            evaluator_doc!()
        ),
        approximate,
    );
}
