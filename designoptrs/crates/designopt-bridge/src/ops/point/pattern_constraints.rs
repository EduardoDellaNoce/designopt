//! Constrained native polling with retained physical observations.

use super::support::*;
use crate::{Args, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::*;
use ndarray::Array1;

option_record!(ConstrainedPatternSearchOptions, "constrained pattern-search" {
    search,
    skip_ruled_out_constraints
});
evidence_record!(ConstrainedPollEvaluation, constraints);
value_record!(ConstrainedPatternSearchIteration {
    iteration,
    starting_point,
    point,
    objective_value,
    constraints,
    violation,
    feasible,
    mesh_size,
    frame_size,
    h_max,
    infeasible_point,
    next_mesh_size,
    poll_complete,
    n_poll_evaluations,
    n_reused_values,
    poll_evaluations,
    accepted,
    counts,
    elapsed_seconds
});
evidence_record!(
    ConstrainedPatternSearchResult,
    initial_constraints,
    final_constraints,
    history
);

/// Poll original scalar/residual pairs with one native row budget and retained witnesses.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let domain = design_box(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let settings = options::<ConstrainedPatternSearchOptions>(args)?;
    let objective = args.callback("objective")?;
    let constraints = args.callback("constraints")?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let rows = vectorized(args)?;
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: rows,
    };
    let mut residual = HostConstraints {
        callbacks: &callbacks,
        callback: constraints,
        vectorized: rows,
    };
    let mut nonlinear = super::constrained::nonlinear_constraints(args, &mut residual)?;
    let mut observer = |record: &ConstrainedPatternSearchIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    Ok(callbacks
        .finish(pattern_search_with_constraints(
            &mut scalar,
            initial.view(),
            &domain,
            &mut nonlinear,
            &settings,
            progress.map(|_| &mut observer as &mut ConstrainedPatternSearchProgressCallback<'_>),
        ))?
        .value())
}

/// Register constrained polling with original signed residuals and exact paired counts.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "pattern_search_with_constraints",
        const {
            &[
                p("objective", K::Callback),
                p("initial_point", K::RealArray),
                p("bounds", K::Object),
                p("constraints", K::Callback),
                k("nonfinite_policy", K::Text, "error"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Poll the objective and then the combined constraints. Set options.search.constraint_handling to current (default) for feasibility-first ranking or progressive-barrier to poll feasible and infeasible centers. The barrier keeps all constraint rows. Set options.search.reuse_poll_values to true for deterministic callbacks to reuse complete observations at exact repeats. With vectorized=True both callbacks receive a matrix of design rows.",
        solve,
    );
}
