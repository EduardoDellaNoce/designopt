//! Feasibility-first native coordinate polling with retained physical observations.

use super::support::*;
use crate::{Args, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::*;
use ndarray::{Array1, ArrayView1};

option_record!(ConstrainedPatternSearchOptions, "constrained pattern-search" { search });
value_record!(ConstrainedPollEvaluation {
    point,
    objective_value,
    constraints,
    violation,
    feasible,
    accepted
});
value_record!(ConstrainedPatternSearchIteration {
    iteration,
    starting_point,
    point,
    objective_value,
    constraints,
    violation,
    feasible,
    mesh_size,
    next_mesh_size,
    poll_complete,
    n_poll_evaluations,
    poll_evaluations,
    accepted,
    counts,
    elapsed_seconds
});
value_record!(ConstrainedPatternSearchResult {
    point,
    objective_value,
    initial_point,
    initial_objective_value,
    initial_constraints,
    final_constraints,
    violation,
    status,
    solver_status,
    success,
    feasible,
    message,
    n_iterations,
    counts,
    rejected_evaluations,
    final_mesh_size,
    elapsed_seconds,
    history
});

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
    let mut scalar =
        |point: ArrayView1<'_, f64>| callbacks.call(objective, vec![point.value()], None);
    let mut residual = |point: ArrayView1<'_, f64>| {
        callbacks.call::<ConstraintResiduals>(constraints, vec![point.value()], None)
    };
    let tolerances = super::constrained::tolerances(args, initial.view(), &mut residual)?;
    let mut nonlinear = NonlinearConstraints::new(&mut residual, tolerances)?;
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

/// Register feasibility-first polling with original signed residuals and exact paired counts.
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
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
            ]
        },
        "Poll physical objective then combined constraints. The native ledger preserves partial admission, feasible=None, solver_status, and each retained observation.",
        solve,
    );
}
