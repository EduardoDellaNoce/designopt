//! Native scalar searches and counted custom line-search selections.

use super::support::*;
use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallbackRef, ParamKind as K, Registry, Value,
};
use designopt_point::line_search::*;
use designopt_point::{LineSearchIteration, LineSearchResult, Objective, PointBounds};
use ndarray::{Array1, ArrayView1};

option_record!(GoldenSectionOptions, "golden-section" { max_iterations, sectioning_relative_tolerance,
    initial_step, initial_step_relative_factor, bracketing_update_factor, retain_history });
option_record!(BacktrackingOptions, "Armijo" { initial_step, max_iterations,
    sufficient_decrease_fraction, step_contraction_factor, retain_history });
value_record!(ScalarLineSearchResult {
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
        match designopt_core::choice!(kind, ["golden-section", "backtracking_search"]) {
            Some("golden-section") => {
                Ok(Self::GoldenSection(GoldenSectionOptions::read(&settings)?))
            }
            Some("backtracking_search") => Ok(Self::Armijo(BacktrackingOptions::read(&settings)?)),
            _ => Err(BridgeError::invalid(
                "line_search.kind must be golden-section or backtracking_search",
            )),
        }
    }
}

/// Run native golden-section search over the supplied nonnegative ray interval.
fn golden(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    standalone(args, context, false)
}
/// Run native Armijo backtracking with an optional directional derivative.
fn armijo(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    standalone(args, context, true)
}
/// Bind common standalone inputs. Native routines own all line mathematics and evaluations.
fn standalone(args: &Args, context: &mut CallContext, backtracking: bool) -> BridgeResult<Value> {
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
    let constraint = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?;
    let evaluation = args.optional("evaluation");
    if constraint.is_none() {
        super::constrained::reject_unused_tolerances(args)?;
    }
    // With constraints or a merit policy, the search minimizes the merit of an objective evaluator and
    // keeps the decomposition record of the accepted design, as DesignOptPy does with an evaluator.
    let result = if constraint.is_some() || evaluation.is_some() {
        let policy = super::merit::evaluation_options(evaluation, &callbacks)?;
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
            policy,
        )?;
        if backtracking {
            backtracking_search_with_evaluator(
                &mut evaluator,
                start.view(),
                direction.view(),
                maximum,
                domain.as_ref(),
                optional(args, "directional_derivative")?,
                &options::<BacktrackingOptions>(args)?,
                starting_value,
            )
        } else {
            golden_section_search_with_evaluator(
                &mut evaluator,
                start.view(),
                direction.view(),
                maximum,
                domain.as_ref(),
                &options::<GoldenSectionOptions>(args)?,
                starting_value,
            )
        }
    } else if backtracking {
        backtracking_search(
            &mut scalar,
            start.view(),
            direction.view(),
            maximum,
            domain.as_ref(),
            optional(args, "directional_derivative")?,
            &options::<BacktrackingOptions>(args)?,
            starting_value,
        )
    } else {
        golden_section_search(
            &mut scalar,
            start.view(),
            direction.view(),
            maximum,
            domain.as_ref(),
            &options::<GoldenSectionOptions>(args)?,
            starting_value,
        )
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
                working_interval: <(f64, f64)>::read(field(record, "working_interval")?)?,
            });
        }
    }
    Ok(LineSearchResult {
        step_size: field(value, "step_size")?.as_real()?,
        converged: field(value, "converged")?.as_bool()?,
        n_trials: probes,
        iterations,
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

/// Expand to the shared documentation of the evaluator form of both standalone searches.
macro_rules! evaluator_doc {
    () => {
        "With constraints (ConstraintResiduals replies, physical tolerances, and nonfinite_policy error or reject, as in optimize_constrained) or evaluation (an EvaluationOptions merit record; default: the raw objective), the search minimizes the merit of an objective evaluator: every trial is one evaluator row, so the penalties and the barrier run for every trial, and accepted_evaluation holds the decomposition record of the accepted design. A +inf trial merit (barrier boundary, saturated penalty, or rejected design) stays +inf and is rejected at any finite merit. Tolerances without constraints fail."
    };
}

/// Register both standalone search contracts. Custom search is an optimize callback.
pub(super) fn register(registry: &mut Registry) {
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
}
