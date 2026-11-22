//! Bounded native coefficient recovery, independent sampled validation, and callback programs.

use super::support::*;
use crate::{
    Args, BridgeResult, CallContext, Class, Getter, Method, ObjectCell, ObjectRef, Operation,
    ParamKind as K, Registry, Value,
};
use designopt_point::coefficients::*;
use designopt_point::programming::*;
use ndarray::{Array1, Array2, Array3, ArrayView2};
use std::collections::BTreeMap;

option_record!(CoefficientProbeOptions, "coefficient probe" { bounds, center, scale, batch_size, retain_probes,
    max_evaluations });
option_record!(CallbackProgramOptions, "callback-program" { probes, validate_model, validation_tolerance });
value_record!(CoefficientEvaluationCounts { rows, batches });
value_record!(CoefficientEvaluation {
    points,
    values,
    batch_metadata
});
value_record!(ProgramBounds { lower, upper });
value_record!(CoefficientRecoveryEvidence {
    bounds,
    center,
    scale,
    free_coordinates,
    unresolved_outputs,
    counts,
    evaluation,
    elapsed_seconds
});
value_record!(CoefficientValidationEvidence {
    passed,
    tolerance,
    maximum_level_error,
    maximum_variation_error,
    counts,
    evaluation,
    predictions,
    message,
    elapsed_seconds
});
value_record!(ProgramValidationEvidence {
    passed,
    objective,
    constraints
});
value_record!(CallbackProgramQualification {
    inequality,
    equality,
    feasible,
    counts
});

impl FromValue for ProgramBounds {
    /// Read explicit lower and upper endpoint vectors. Delegate infinity and order checks to native code.
    fn read(value: &Value) -> BridgeResult<Self> {
        Args::options(value, "probe bounds", &["lower", "upper"])?;
        Ok(Self::new(
            Array1::read(field(value, "lower")?)?,
            Array1::read(field(value, "upper")?)?,
        )?)
    }
}

macro_rules! owned_coefficients {
    ($ty:ty, $class:literal) => {
        impl ToValue for $ty {
            /// Convert between an owned typed boundary value and its exact native field domain.
            fn value(&self) -> Value {
                Value::Object(ObjectCell::new($class, self.clone()))
            }
        }
        impl FromValue for $ty {
            /// Convert between an owned typed boundary value and its exact native field domain.
            fn read(value: &Value) -> BridgeResult<Self> {
                value
                    .as_object()?
                    .with::<Self, _>(|state| Ok(state.clone()))
            }
        }
    };
}
owned_coefficients!(AffineCoefficients, "AffineCoefficients");
owned_coefficients!(QuadraticCoefficients, "QuadraticCoefficients");
owned_coefficients!(FunctionEvaluation, "FunctionEvaluation");

impl<T: ToValue> ToValue for CoefficientRecovery<T> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::Record(vec![
            ("models".into(), self.models.value()),
            ("evidence".into(), self.evidence.value()),
        ])
    }
}
impl<P: ToValue> ToValue for ProgramRecovery<P> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::Record(vec![
            ("program".into(), self.program.value()),
            ("objective_evidence".into(), self.objective_evidence.value()),
            (
                "constraint_evidence".into(),
                self.constraint_evidence.value(),
            ),
            ("validation".into(), self.validation.value()),
            ("elapsed_seconds".into(), self.elapsed_seconds.value()),
        ])
    }
}
impl<P: ToValue> ToValue for CallbackProgramResult<P> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::Record(vec![
            ("objective_counts".into(), self.objective_counts.value()),
            ("constraint_counts".into(), self.constraint_counts.value()),
            (
                "final_qualification".into(),
                self.final_qualification.value(),
            ),
            ("recovery".into(), self.recovery.value()),
            ("solver_result".into(), self.solver_result.value()),
            ("elapsed_seconds".into(), self.elapsed_seconds.value()),
        ])
    }
}

/// Preserve unresolved-output warnings from native recovery without changing the coefficient model.
fn warn(context: &mut CallContext, evidence: &CoefficientRecoveryEvidence) {
    for (group, outputs) in evidence.unresolved_outputs.iter().enumerate() {
        if !outputs.is_empty() {
            context.warn("RuntimeWarning", format!("coefficient recovery is unresolved at the callback's floating-point resolution for group {group}, output(s) {outputs:?}; increase the probe scale or subtract the known offset"));
        }
    }
}
/// Emit warnings separately for the objective and combined constraint recovery routes.
fn warn_recovery<P>(context: &mut CallContext, recovery: &ProgramRecovery<P>) {
    warn(context, &recovery.objective_evidence);
    if let Some(evidence) = &recovery.constraint_evidence {
        warn(context, evidence);
    }
}

/// Own grouped output matrices and optional string metadata without interpreting the application data.
fn evaluation_new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(FunctionEvaluation {
        values: Vec::<Array2<f64>>::read(args.required("values")?)?,
        metadata: optional::<BTreeMap<String, String>>(args, "metadata")?.unwrap_or_default(),
    }
    .value())
}
/// Own one output matrix as a single group without metadata.
fn evaluation_single(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(FunctionEvaluation::single(Array2::read(args.required("values")?)?).value())
}
/// Own finite affine coefficients and validate output dimensions with an empty native evaluation.
fn affine_new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let model = AffineCoefficients {
        linear: Array2::read(args.required("linear")?)?,
        constant: Array1::read(args.required("constant")?)?,
    };
    model.evaluate(Array2::zeros((0, model.linear.ncols())).view())?;
    Ok(model.value())
}
/// Own finite quadratic coefficients and validate native dimensions without sample work.
fn quadratic_new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let model = QuadraticCoefficients {
        quadratic: Array3::read(args.required("quadratic")?)?,
        linear: Array2::read(args.required("linear")?)?,
        constant: Array1::read(args.required("constant")?)?,
    };
    model.evaluate(Array2::zeros((0, model.linear.ncols())).view())?;
    Ok(model.value())
}
object_getter!(evaluation_values, FunctionEvaluation, values);
object_getter!(evaluation_metadata, FunctionEvaluation, metadata);
object_getter!(affine_linear, AffineCoefficients, linear);
object_getter!(affine_constant, AffineCoefficients, constant);
object_getter!(quadratic_quadratic, QuadraticCoefficients, quadratic);
object_getter!(quadratic_linear, QuadraticCoefficients, linear);
object_getter!(quadratic_constant, QuadraticCoefficients, constant);

/// Evaluate copied finite sample rows with native affine coefficients.
fn affine_evaluate(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let points = Array2::read(args.required("points")?)?;
    object.with::<AffineCoefficients, _>(|model| Ok(model.evaluate(points.view())?.value()))
}
/// Evaluate copied finite sample rows with native x.T*Q*x coefficients.
fn quadratic_evaluate(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let points = Array2::read(args.required("points")?)?;
    object.with::<QuadraticCoefficients, _>(|model| Ok(model.evaluate(points.view())?.value()))
}

/// Recover native affine coefficient groups and keep bounded probe evidence and warnings.
fn extract_affine(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let function = args
        .optional("function")
        .map(Value::as_callback)
        .transpose()?;
    let settings = options::<CoefficientProbeOptions>(args)?;
    let callbacks = Callbacks::new(context);
    let mut evaluate = |points: ArrayView2<'_, f64>| {
        callbacks.call::<FunctionEvaluation>(
            function.expect("supplied function"),
            vec![points.value()],
            None,
        )
    };
    let result = callbacks.finish(extract_affine_coefficients(
        function.map(|_| &mut evaluate as &mut dyn CoefficientFunction),
        args.usize("dimension")?,
        &settings,
    ))?;
    warn(context, &result.evidence);
    Ok(result.value())
}
/// Recover native quadratic coefficient groups and keep all unidentified-output evidence.
fn extract_quadratic(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let function = args
        .optional("function")
        .map(Value::as_callback)
        .transpose()?;
    let settings = options::<CoefficientProbeOptions>(args)?;
    let callbacks = Callbacks::new(context);
    let mut evaluate = |points: ArrayView2<'_, f64>| {
        callbacks.call::<FunctionEvaluation>(
            function.expect("supplied function"),
            vec![points.value()],
            None,
        )
    };
    let result = callbacks.finish(extract_quadratic_coefficients(
        function.map(|_| &mut evaluate as &mut dyn CoefficientFunction),
        args.usize("dimension")?,
        &settings,
    ))?;
    warn(context, &result.evidence);
    Ok(result.value())
}
/// Compare affine models with independent native samples. Sample agreement is not a polynomial identity proof.
fn validate_affine(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let function = args.callback("function")?;
    let models = Vec::<AffineCoefficients>::read(args.required("models")?)?;
    let callbacks = Callbacks::new(context);
    let mut evaluate = |points: ArrayView2<'_, f64>| {
        callbacks.call::<FunctionEvaluation>(function, vec![points.value()], None)
    };
    Ok(callbacks
        .finish(validate_affine_coefficients(
            &mut evaluate,
            &models,
            &options::<CoefficientProbeOptions>(args)?,
            optional(args, "tolerance")?.unwrap_or(1e-8),
        ))?
        .value())
}
/// Compare quadratic models with independent native samples and return actual route counts.
fn validate_quadratic(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let function = args.callback("function")?;
    let models = Vec::<QuadraticCoefficients>::read(args.required("models")?)?;
    let callbacks = Callbacks::new(context);
    let mut evaluate = |points: ArrayView2<'_, f64>| {
        callbacks.call::<FunctionEvaluation>(function, vec![points.value()], None)
    };
    Ok(callbacks
        .finish(validate_quadratic_coefficients(
            &mut evaluate,
            &models,
            &options::<CoefficientProbeOptions>(args)?,
            optional(args, "tolerance")?.unwrap_or(1e-8),
        ))?
        .value())
}

/// Share conversion only. Every branch calls its corresponding native recovery or solve function.
fn program(
    args: &Args,
    context: &mut CallContext,
    quadratic: bool,
    solve: bool,
) -> BridgeResult<Value> {
    let bounds = ProgramBounds::new(
        Array1::read(args.required("lower")?)?,
        Array1::read(args.required("upper")?)?,
    )?;
    let settings = options::<CallbackProgramOptions>(args)?;
    let objective = args.callback("objective")?;
    let constraints = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut scalar = |points: ArrayView2<'_, f64>| {
        callbacks.call::<FunctionEvaluation>(objective, vec![points.value()], None)
    };
    let mut residual = |points: ArrayView2<'_, f64>| {
        callbacks.call::<FunctionEvaluation>(
            constraints.expect("supplied constraints"),
            vec![points.value()],
            None,
        )
    };
    let residual = constraints.map(|_| &mut residual as &mut dyn CoefficientFunction);
    if solve {
        let initial = Array1::read(args.required("initial_point")?)?;
        if quadratic {
            let solver = optional::<ActiveSetOptions>(args, "solver_options")?.unwrap_or_default();
            let result = callbacks.finish(solve_quadratic_program_callbacks(
                &mut scalar,
                residual,
                initial.view(),
                &bounds,
                &settings,
                &solver,
            ))?;
            warn_recovery(context, &result.recovery);
            Ok(result.value())
        } else {
            let solver = optional::<SimplexOptions>(args, "solver_options")?.unwrap_or_default();
            let result = callbacks.finish(solve_linear_program_callbacks(
                &mut scalar,
                residual,
                initial.view(),
                &bounds,
                &settings,
                &solver,
            ))?;
            warn_recovery(context, &result.recovery);
            Ok(result.value())
        }
    } else if quadratic {
        let result = callbacks.finish(recover_quadratic_program(
            &mut scalar,
            residual,
            &bounds,
            &settings,
        ))?;
        warn_recovery(context, &result);
        Ok(result.value())
    } else {
        let result = callbacks.finish(recover_linear_program(
            &mut scalar,
            residual,
            &bounds,
            &settings,
        ))?;
        warn_recovery(context, &result);
        Ok(result.value())
    }
}
/// Recover a linear program with native bounded callbacks and optional sampled validation.
fn recover_linear(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    program(args, context, false, false)
}
/// Recover a quadratic program with native bounded callbacks and optional sampled validation.
fn recover_quadratic(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    program(args, context, true, false)
}
/// Recover and solve a linear callback program. Failed sampled validation retains solver_result=None.
fn solve_linear(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    program(args, context, false, true)
}
/// Recover and solve a quadratic callback program with native final physical qualification.
fn solve_quadratic(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    program(args, context, true, true)
}

/// Register coefficient objects, grouped callback records, and all bounded recovery workflows.
pub(super) fn register(registry: &mut Registry) {
    registry
        .register_class(Class {
            name: "FunctionEvaluation",
            doc: "Owned finite callback output groups and string metadata.",
            constructor: Some(Operation {
                name: "FunctionEvaluation",
                family: "point",
                doc: "Own a list of sample-major output matrices and optional metadata.",
                params: const { &[p("values", K::List), k("metadata", K::Any, "None")] },
                run: evaluation_new,
            }),
            methods: &[],
            getters: &[
                Getter {
                    name: "values",
                    doc: "Copied output matrices.",
                    get: evaluation_values,
                },
                Getter {
                    name: "metadata",
                    doc: "Copied string metadata.",
                    get: evaluation_metadata,
                },
            ],
        })
        .expect("unique FunctionEvaluation");
    registry
        .register_class(Class {
            name: "AffineCoefficients",
            doc: "Finite output-by-variable affine coefficients.",
            constructor: Some(Operation {
                name: "AffineCoefficients",
                family: "point",
                doc: "Own finite linear matrix and constant vector.",
                params: const { &[p("linear", K::RealArray), p("constant", K::RealArray)] },
                run: affine_new,
            }),
            methods: const {
                &[Method {
                    name: "evaluate",
                    doc: "Evaluate finite sample-major rows natively.",
                    params: const { &[p("points", K::RealArray)] },
                    run: affine_evaluate,
                }]
            },
            getters: &[
                Getter {
                    name: "linear",
                    doc: "Copied coefficient matrix.",
                    get: affine_linear,
                },
                Getter {
                    name: "constant",
                    doc: "Copied constant vector.",
                    get: affine_constant,
                },
            ],
        })
        .expect("unique AffineCoefficients");
    registry
        .register_class(Class {
            name: "QuadraticCoefficients",
            doc: "Finite x.T*Q*x response coefficients without a one-half factor.",
            constructor: Some(Operation {
                name: "QuadraticCoefficients",
                family: "point",
                doc: "Own output-by-variable-by-variable tensors, linear matrix, and constants.",
                params: const {
                    &[
                        p("quadratic", K::RealArray),
                        p("linear", K::RealArray),
                        p("constant", K::RealArray),
                    ]
                },
                run: quadratic_new,
            }),
            methods: const {
                &[Method {
                    name: "evaluate",
                    doc: "Evaluate finite sample-major rows natively.",
                    params: const { &[p("points", K::RealArray)] },
                    run: quadratic_evaluate,
                }]
            },
            getters: &[
                Getter {
                    name: "quadratic",
                    doc: "Copied coefficient tensor.",
                    get: quadratic_quadratic,
                },
                Getter {
                    name: "linear",
                    doc: "Copied linear matrix.",
                    get: quadratic_linear,
                },
                Getter {
                    name: "constant",
                    doc: "Copied constants.",
                    get: quadratic_constant,
                },
            ],
        })
        .expect("unique QuadraticCoefficients");
    add(
        registry,
        "FunctionEvaluation.single",
        const { &[p("values", K::RealArray)] },
        "Own one output matrix as one FunctionEvaluation group.",
        evaluation_single,
    );
    add(
        registry,
        "extract_affine_coefficients",
        const {
            &[
                p("function", K::Any),
                p("dimension", K::UInt),
                k("options", K::Any, "None"),
            ]
        },
        "Recover native affine models from bounded callback batches. Function may be None. Return models, actual counts, optional probes, and unresolved-output warnings. Probe options take max_evaluations (None: no cap) on the callback rows of the recovery; a probe plan above the cap fails before any callback. Evidence reports the declared probe bounds {lower, upper}, with infinities for absent bounds.",
        extract_affine,
    );
    add(
        registry,
        "extract_quadratic_coefficients",
        const {
            &[
                p("function", K::Any),
                p("dimension", K::UInt),
                k("options", K::Any, "None"),
            ]
        },
        "Recover native quadratic models from bounded callback batches. Function may be None. Preserve unidentified fixed-coordinate and unresolved-output evidence. Probe options take max_evaluations (None: no cap) on the callback rows of the recovery; a probe plan above the cap fails before any callback. Evidence reports the declared probe bounds {lower, upper}, with infinities for absent bounds.",
        extract_quadratic,
    );
    add(
        registry,
        "validate_affine_coefficients",
        const {
            &[
                p("function", K::Callback),
                p("models", K::List),
                k("options", K::Any, "None"),
                k("tolerance", K::Real, "1e-8"),
            ]
        },
        "Validate affine models against independent native samples. Return normalized errors and actual callback counts. Sample agreement does not prove identity. Probe options take max_evaluations (None: no cap) on the callback rows of the recovery; a probe plan above the cap fails before any callback. Evidence reports the declared probe bounds {lower, upper}, with infinities for absent bounds.",
        validate_affine,
    );
    add(
        registry,
        "validate_quadratic_coefficients",
        const {
            &[
                p("function", K::Callback),
                p("models", K::List),
                k("options", K::Any, "None"),
                k("tolerance", K::Real, "1e-8"),
            ]
        },
        "Validate quadratic models against independent native samples with retained optional observations and predictions. Probe options take max_evaluations (None: no cap) on the callback rows of the recovery; a probe plan above the cap fails before any callback. Evidence reports the declared probe bounds {lower, upper}, with infinities for absent bounds.",
        validate_quadratic,
    );
    add(
        registry,
        "recover_linear_program",
        const {
            &[
                p("objective", K::Callback),
                p("lower", K::RealArray),
                p("upper", K::RealArray),
                k("constraints", K::Any, "None"),
                k("options", K::Any, "None"),
            ]
        },
        "Recover a native linear coefficient program with separate objective and combined constraint evidence. Probe options take max_evaluations (None: no cap) on the callback rows of the recovery; a probe plan above the cap fails before any callback. Evidence reports the declared probe bounds {lower, upper}, with infinities for absent bounds.",
        recover_linear,
    );
    add(
        registry,
        "recover_quadratic_program",
        const {
            &[
                p("objective", K::Callback),
                p("lower", K::RealArray),
                p("upper", K::RealArray),
                k("constraints", K::Any, "None"),
                k("options", K::Any, "None"),
            ]
        },
        "Recover a native quadratic coefficient program with independent sampled validation. Probe options take max_evaluations (None: no cap) on the callback rows of the recovery; a probe plan above the cap fails before any callback. Evidence reports the declared probe bounds {lower, upper}, with infinities for absent bounds.",
        recover_quadratic,
    );
    add(
        registry,
        "solve_linear_program_callbacks",
        const {
            &[
                p("objective", K::Callback),
                p("initial_point", K::RealArray),
                p("lower", K::RealArray),
                p("upper", K::RealArray),
                k("constraints", K::Any, "None"),
                k("options", K::Any, "None"),
                k("solver_options", K::Any, "None"),
            ]
        },
        "Recover, validate, and solve a native callback linear program. Preserve separate row/batch scopes and final physical qualification. Probe options take max_evaluations (None: no cap) on the callback rows of the recovery; a probe plan above the cap fails before any callback. Evidence reports the declared probe bounds {lower, upper}, with infinities for absent bounds.",
        solve_linear,
    );
    add(
        registry,
        "solve_quadratic_program_callbacks",
        const {
            &[
                p("objective", K::Callback),
                p("initial_point", K::RealArray),
                p("lower", K::RealArray),
                p("upper", K::RealArray),
                k("constraints", K::Any, "None"),
                k("options", K::Any, "None"),
                k("solver_options", K::Any, "None"),
            ]
        },
        "Recover, validate, and solve a native callback quadratic program. Rejected validation leaves solver_result unavailable. Probe options take max_evaluations (None: no cap) on the callback rows of the recovery; a probe plan above the cap fails before any callback. Evidence reports the declared probe bounds {lower, upper}, with infinities for absent bounds.",
        solve_quadratic,
    );
}
