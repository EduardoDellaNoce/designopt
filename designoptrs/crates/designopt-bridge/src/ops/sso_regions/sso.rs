//! Native sso options and operation handlers.

use super::evaluators::{CallbackSet, Evaluator};
use super::shared::*;
use crate::ops::evidence::{array_value, to_value, to_value_replacing};
use crate::*;
use designopt_core::DesignBox;
use designopt_core::{BadScorePolicy, DeficitScoringPolicy, GoodScorePolicy};
use designopt_sso::*;
use ndarray::{Array1, ArrayView1, ArrayView2};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Build an invalid-choice error from the option name and rejected text.
fn invalid_choice(name: &str, value: &str) -> BridgeError {
    BridgeError::invalid(format!("invalid {name}: {value}"))
}

/// Read scoring_from_value inputs with strict typed values and unchanged native defaults.
pub(super) fn scoring_from_value(dictionary: &Value) -> BridgeResult<DeficitScoringPolicy> {
    let mut policy = DeficitScoringPolicy::default();
    for (key, value) in dictionary.as_record()? {
        let name = key.clone();
        let choice: String = read(value)?;
        match name.as_str() {
            "good" => {
                policy.good = GoodScorePolicy::from_name(&choice)
                    .ok_or_else(|| invalid_choice("good score policy", &choice))?;
            }
            "bad" => {
                policy.bad = BadScorePolicy::from_name(&choice)
                    .ok_or_else(|| invalid_choice("bad score policy", &choice))?;
            }
            _ => {
                return Err(BridgeError::invalid(format!(
                    "unknown scoring option: {name}"
                )));
            }
        }
    }
    Ok(policy)
}

/// Read trim_options inputs with strict typed values and unchanged native defaults.
fn trim_options(dictionary: Option<&Value>) -> BridgeResult<TrimOptions> {
    let mut options = TrimOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            match name.as_str() {
                "slack" => options.slack = read(value)?,
                "maximum_passes" => options.maximum_passes = read(value)?,
                "passes" => {
                    let choice = value.as_text()?;
                    options.passes = TrimmingPasses::from_name(choice)
                        .ok_or_else(|| invalid_choice("passes", choice))?;
                }
                "workers" => {
                    options.workers = designopt_core::parallel::WorkerCount::new(read(value)?)
                        .ok_or_else(|| BridgeError::invalid("trimming workers must be positive"))?
                }
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown trimming option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read sso_options inputs with strict typed values and unchanged native defaults.
/// A box run keeps no physical score, so the record has no physical scoring keys. An unknown key is an input error.
pub(super) fn sso_options(dictionary: Option<&Value>) -> BridgeResult<BoxSsoOptions> {
    let mut options = BoxSsoOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            match name.as_str() {
                "requirement_space" => {
                    let choice = value.as_text()?;
                    options.requirement_space = RequirementSpace::from_name(choice)
                        .ok_or_else(|| invalid_choice("requirement_space", choice))?;
                }
                "number_samples" => options.number_samples = read(value)?,
                "performance_scoring" => options.performance_scoring = scoring_from_value(value)?,
                "performance_weights" => {
                    options.performance_weights = if matches!(value, Value::None) {
                        None
                    } else {
                        scalar_vector(value)?
                    }
                }
                "exploration_samples" => options.exploration_samples = read(value)?,
                "consolidation_samples" => options.consolidation_samples = read(value)?,
                "maximum_iterations" => options.maximum_iterations = read(value)?,
                "maximum_exploration_iterations" => {
                    options.maximum_exploration_iterations = read(value)?
                }
                "maximum_consolidation_iterations" => {
                    options.maximum_consolidation_iterations = read(value)?
                }
                "maximum_function_evaluations" => {
                    options.maximum_function_evaluations = read(value)?
                }
                "maximum_exploration_evaluations" => {
                    options.maximum_exploration_evaluations = read(value)?
                }
                "maximum_consolidation_evaluations" => {
                    options.maximum_consolidation_evaluations = read(value)?
                }
                "growth_rate" => options.growth_rate = read(value)?,
                "adaptive_growth" => options.adaptive_growth = read(value)?,
                "do_not_adapt_on_full_purity" => options.do_not_adapt_on_full_purity = read(value)?,
                "minimum_growth_rate" => options.minimum_growth_rate = read(value)?,
                "maximum_growth_rate" => options.maximum_growth_rate = read(value)?,
                "minimum_purity_for_adaptation" => {
                    options.minimum_purity_for_adaptation = read(value)?
                }
                "maximum_purity_for_adaptation" => {
                    options.maximum_purity_for_adaptation = read(value)?
                }
                "minimum_growth_factor" => options.minimum_growth_factor = read(value)?,
                "maximum_growth_factor" => options.maximum_growth_factor = read(value)?,
                "target_accepted_fraction" => options.target_accepted_fraction = read(value)?,
                "minimum_purity_reset" => options.minimum_purity_reset = read(value)?,
                "growth_adaptation" => {
                    let choice = value.as_text()?;
                    options.growth_adaptation = GrowthAdaptation::from_name(choice)
                        .ok_or_else(|| invalid_choice("growth_adaptation", choice))?;
                }
                "exploration_geometry_tolerance" => {
                    options.exploration_geometry_tolerance = read(value)?
                }
                "exploration_purity" => options.exploration_purity = read(value)?,
                "consolidation_purity" => options.consolidation_purity = read(value)?,
                "fixed_exploration_iterations" => {
                    options.fixed_exploration_iterations = read(value)?
                }
                "fixed_consolidation_iterations" => {
                    options.fixed_consolidation_iterations = read(value)?
                }
                "trimming_order" => {
                    let choice = value.as_text()?;
                    options.trimming_order = TrimmingOrderMode::from_name(choice)
                        .ok_or_else(|| invalid_choice("trimming_order", choice))?;
                }
                "leanness_order" => {
                    let choice = value.as_text()?;
                    options.leanness_order = TrimmingOrderMode::from_name(choice)
                        .ok_or_else(|| invalid_choice("leanness_order", choice))?;
                }
                "minimum_growth_exponent" => options.minimum_growth_exponent = read(value)?,
                "save_evaluation_metadata" => options.save_evaluation_metadata = read(value)?,
                "trimming" => options.trimming = trim_options(Some(value))?,
                "apply_leanness" => {
                    let choice = value.as_text()?;
                    options.apply_leanness = LeannessPolicy::from_name(choice)
                        .ok_or_else(|| invalid_choice("apply_leanness", choice))?;
                }
                "retain_history" => options.retain_history = read(value)?,
                "save_evaluated_samples" => options.save_evaluated_samples = read(value)?,
                "save_evaluation" => options.save_evaluation = read(value)?,
                "save_labels" => options.save_labels = read(value)?,
                "save_geometry_change" => options.save_geometry_change = read(value)?,
                "save_candidate_box_before_trim" => {
                    options.save_candidate_box_before_trim = read(value)?
                }
                "save_candidate_box_after_trim" => {
                    options.save_candidate_box_after_trim = read(value)?
                }
                _ => return Err(BridgeError::invalid(format!("unknown box option: {name}"))),
            }
        }
    }
    Ok(options)
}

/// Copy complete native defaults and effective options with stable enum tags and typed arrays.
pub(super) fn options_value(options: &BoxSsoOptions) -> BridgeResult<Value> {
    to_value(options)
}
/// Preserve selected native trimming geometry and actual search-completeness evidence.
///
/// The record also has `all_requested_exclusions_removed`: true when `residual_exclusion_indices` is
/// empty. Serde does not write the native method, so the bridge adds the key.
pub(super) fn trim_value(result: &TrimResult) -> BridgeResult<Value> {
    let mut value = to_value_replacing(result, &["candidate_box"])?;
    set(
        &mut value,
        "candidate_box",
        box_value(&result.candidate_box),
    )?;
    set(
        &mut value,
        "all_requested_exclusions_removed",
        Value::Bool(result.all_requested_exclusions_removed()),
    )?;
    Ok(value)
}
/// Copy an iteration with canonical geometry/evaluation objects and None for disabled diagnostics.
/// Each replaced field is serialized once: as a typed conversion, not first through serde.
fn iteration_value(record: &BoxIterationRecord) -> BridgeResult<Value> {
    let mut value = to_value_replacing(
        record,
        &[
            "candidate_box_before_trim",
            "candidate_box_after_trim",
            "evaluation",
            "trimming",
        ],
    )?;
    set(
        &mut value,
        "candidate_box_before_trim",
        record
            .candidate_box_before_trim
            .as_ref()
            .map(box_value)
            .unwrap_or(Value::None),
    )?;
    set(
        &mut value,
        "candidate_box_after_trim",
        record
            .candidate_box_after_trim
            .as_ref()
            .map(box_value)
            .unwrap_or(Value::None),
    )?;
    set(
        &mut value,
        "evaluation",
        record
            .evaluation
            .as_ref()
            .map(evaluation_value)
            .unwrap_or(Value::None),
    )?;
    set(
        &mut value,
        "trimming",
        record
            .trimming
            .as_ref()
            .map(trim_value)
            .transpose()?
            .unwrap_or(Value::None),
    )?;
    // Serde skips the shared metadata, so the bridge adds the key.
    set(
        &mut value,
        "evaluation_metadata",
        crate::ops::metadata::to_host(record.evaluation_metadata.as_ref())?,
    )?;
    Ok(value)
}
/// Copy a native candidate result without inventing an optimality or feasibility signal.
/// Each replaced field is serialized once: as a typed conversion, not first through serde.
pub(super) fn result_value(result: &BoxOptimizationResult) -> BridgeResult<Value> {
    let mut value = to_value_replacing(
        result,
        &[
            "initial_design",
            "design_space",
            "candidate_box",
            "options",
            "iterations",
        ],
    )?;
    set(
        &mut value,
        "initial_design",
        box_value(&result.initial_design),
    )?;
    set(&mut value, "design_space", box_value(&result.design_space))?;
    set(
        &mut value,
        "candidate_box",
        box_value(&result.candidate_box),
    )?;
    set(&mut value, "options", options_value(&result.options)?)?;
    set(
        &mut value,
        "evaluator_snapshot",
        crate::ops::metadata::to_host(result.evaluator_snapshot.as_ref())?,
    )?;
    set(
        &mut value,
        "iterations",
        Value::List(
            result
                .iterations
                .iter()
                .map(iteration_value)
                .collect::<BridgeResult<_>>()?,
        ),
    )?;
    Ok(value)
}
/// Supply custom samples using an independent seed drawn from the optimizer's explicit generator.
///
/// The host callback receives `[box, count, seed]`: the proposal box, the positive row count, and a
/// `u64` seed that the native generator draws for this call. It returns a `(count, dimension)` real
/// matrix. Native code checks the shape, finiteness, and box membership of the rows. The box run,
/// the component runs, and the component feasible samplers share this protocol.
pub(super) struct HostSampler {
    callback: CallbackRef,
    slot: LatchSlot,
}
impl HostSampler {
    /// Read an optional host sampler callback and attach it to the operation latch.
    ///
    /// Input: the omitted, None, or callback argument and the operation context. Output: `None`
    /// for an omitted or None argument, else the adapter; a non-callback value is a type error.
    pub(super) fn optional(
        value: Option<&Value>,
        context: &CallContext,
    ) -> BridgeResult<Option<Self>> {
        value
            .map(|value| {
                let slot = LatchSlot::default();
                slot.activate(context);
                Ok(Self {
                    callback: value.as_callback()?.clone(),
                    slot,
                })
            })
            .transpose()
    }
}
impl BoxSampler for HostSampler {
    /// Copy bounds, count, and native-derived u64 seed. Native code validates returned rows and containment.
    fn sample(
        &mut self,
        bounds: &DesignBox,
        count: usize,
        rng: &mut dyn RngCore,
    ) -> designopt_core::Result<ndarray::Array2<f64>> {
        self.slot
            .invoke(
                &self.callback,
                vec![
                    box_value(bounds),
                    Value::UInt(count as u64),
                    Value::UInt(rng.next_u64()),
                ],
            )
            .and_then(|value| matrix(&value))
            .map_err(native_callback)
    }
}
/// Custom geometric trimmer. Native workflow validates containment and actual residual evidence.
struct HostTrimmer {
    callback: CallbackRef,
    slot: LatchSlot,
}
impl BoxTrimmer for HostTrimmer {
    /// Read the host reply: the five required keys `candidate_box`, `measure`, `passes_completed`,
    /// `search_complete`, and `residual_exclusions`. The keys `residual_exclusion_indices` and
    /// `all_requested_exclusions_removed` of a `trim_box` result are accepted and ignored, so a
    /// returned `trim_box` result is a valid reply. The workflow recounts the residual rows and their
    /// count for every trimmer, so these native counts stay authoritative. Another key is an error.
    fn trim(
        &mut self,
        samples: ArrayView2<'_, f64>,
        viable: ArrayView1<'_, bool>,
        orders: &[Vec<usize>],
        candidate: &DesignBox,
        options: &TrimOptions,
        _measure: &BoxMeasure<'_>,
    ) -> designopt_core::Result<TrimResult> {
        let result = (|| {
            let value = self.slot.invoke(
                &self.callback,
                vec![
                    array_value(&samples),
                    array_value(&viable),
                    to_value(orders)?,
                    box_value(candidate),
                    to_value(options)?,
                ],
            )?;
            for (key, _) in value.as_record()? {
                if ![
                    "candidate_box",
                    "measure",
                    "passes_completed",
                    "search_complete",
                    "residual_exclusions",
                    "residual_exclusion_indices",
                    "all_requested_exclusions_removed",
                ]
                .contains(&key.as_str())
                {
                    return Err(BridgeError::invalid("unknown trim result field"));
                }
            }
            Ok(TrimResult {
                candidate_box: design_box(required(&value, "candidate_box")?)?,
                measure: read(required(&value, "measure")?)?,
                passes_completed: read(required(&value, "passes_completed")?)?,
                search_complete: read(required(&value, "search_complete")?)?,
                residual_exclusions: read(required(&value, "residual_exclusions")?)?,
                // The workflow recounts the residual rows for every trimmer.
                residual_exclusion_indices: Vec::new(),
            })
        })();
        result.map_err(native_callback)
    }
}
/// Approximate an acceptable box through the native grow/sample/evaluate/trim workflow.
/// Callback hooks retain original signatures. Finite evidence does not certify unsampled feasibility.
fn optimize(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let initial = design_box(args.required("initial")?)?;
    let domain = design_box(args.required("domain")?)?;
    let options = sso_options(args.optional("options"))?;
    let mut evaluator = Evaluator::new(args.required("evaluator")?, context)?.with_snapshot(
        args.optional("evaluator_snapshot"),
        args.required("evaluator")?,
        context,
    )?;
    let seed = default(args, "seed", 0u64)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let slot = LatchSlot::default();
    slot.activate(context);
    let progress = args
        .optional("progress")
        .map(|v| v.as_callback().cloned())
        .transpose()?;
    let measure = args
        .optional("measure")
        .map(|v| v.as_callback().cloned())
        .transpose()?;
    let growth = args
        .optional("growth_adaptation")
        .map(|v| v.as_callback().cloned())
        .transpose()?;
    let geometry = args
        .optional("geometry_change")
        .map(|v| v.as_callback().cloned())
        .transpose()?;
    let ordering = args
        .optional("ordering")
        .map(|v| v.as_callback().cloned())
        .transpose()?;
    let leanness_ordering = args
        .optional("leanness_ordering")
        .map(|v| v.as_callback().cloned())
        .transpose()?;
    let mut sampler = args
        .optional("sampler")
        .map(|v| {
            Ok::<_, BridgeError>(HostSampler {
                callback: v.as_callback()?.clone(),
                slot: slot.clone(),
            })
        })
        .transpose()?;
    let mut trimmer = args
        .optional("trimmer")
        .map(|v| {
            Ok::<_, BridgeError>(HostTrimmer {
                callback: v.as_callback()?.clone(),
                slot: slot.clone(),
            })
        })
        .transpose()?;
    let mut progress_callback = |record: &BoxIterationRecord| {
        let result = iteration_value(record)
            .and_then(|value| {
                slot.invoke(
                    progress.as_ref().expect("supplied progress callback"),
                    vec![value],
                )
            })
            .and_then(|value| value.as_bool());
        match result {
            Ok(stop) => stop,
            Err(error) => {
                context
                    .failure_latch
                    .capture(HostFailure::new(error.message));
                true
            }
        }
    };
    let measure_callback = |bounds: &DesignBox, fraction: Option<f64>| {
        slot.invoke(
            measure.as_ref().expect("supplied measure callback"),
            vec![box_value(bounds), fraction.map_or(Value::None, Value::Real)],
        )
        .and_then(|value| value.as_real())
        .map_err(native_callback)
    };
    let mut growth_callback = |purity: f64, target: f64, dimension: usize, added_fraction: f64| {
        slot.invoke(
            growth.as_ref().expect("supplied growth callback"),
            vec![
                Value::Real(purity),
                Value::Real(target),
                Value::UInt(dimension as u64),
                Value::Real(added_fraction),
            ],
        )
        .and_then(|value| value.as_real())
        .map_err(native_callback)
    };
    let mut geometry_callback = |previous: &DesignBox, current: &DesignBox| {
        slot.invoke(
            geometry.as_ref().expect("supplied geometry callback"),
            vec![box_value(previous), box_value(current)],
        )
        .and_then(|value| value.as_real())
        .map_err(native_callback)
    };
    let mut order_callback = |scores: ArrayView1<'_, f64>| {
        slot.invoke(
            ordering.as_ref().expect("supplied ordering callback"),
            vec![array_value(&scores)],
        )
        .and_then(|value| read::<Vec<Vec<usize>>>(&value))
        .map_err(native_callback)
    };
    let mut leanness_order_callback = |scores: ArrayView1<'_, f64>| {
        slot.invoke(
            leanness_ordering
                .as_ref()
                .expect("supplied leanness ordering callback"),
            vec![array_value(&scores)],
        )
        .and_then(|value| read::<Vec<Vec<usize>>>(&value))
        .map_err(native_callback)
    };
    let mut scorers = CallbackSet::parse(args.optional("scorers"), &slot, false)?;
    let mut callbacks = BoxSsoCallbacks {
        progress: progress
            .as_ref()
            .map(|_| &mut progress_callback as &mut BoxProgress<'_>),
        measure: measure
            .as_ref()
            .map(|_| &measure_callback as &BoxMeasure<'_>),
        sampler: sampler.as_mut().map(|value| value as &mut dyn BoxSampler),
        trimmer: trimmer.as_mut().map(|value| value as &mut dyn BoxTrimmer),
        growth_adaptation: growth
            .as_ref()
            .map(|_| &mut growth_callback as &mut BoxGrowthAdaptation<'_>),
        geometry_change: geometry
            .as_ref()
            .map(|_| &mut geometry_callback as &mut BoxGeometryChange<'_>),
        scorers: scorers.performance_scorers(),
        ordering: ordering
            .as_ref()
            .map(|_| &mut order_callback as &mut dyn BoxOrdering),
        leanness_ordering: leanness_ordering
            .as_ref()
            .map(|_| &mut leanness_order_callback as &mut dyn BoxOrdering),
    };
    let result = optimize_box_with(
        &mut evaluator,
        &initial,
        &domain,
        &options,
        &mut rng,
        &mut callbacks,
    );
    context.failure_latch.check()?;
    let mut result = result?;
    result.random_provenance = Some(RandomProvenance {
        algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        seed,
    });
    result_value(&result)
}
/// Greedily trim finite sample rows with explicit zero-based exclusion orders and unchanged native defaults.
fn trim(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    let viable: Array1<bool> = read(args.required("viable")?)?;
    // Without a candidate, trimming starts from the bounding box of all sample rows.
    let candidate = match args.optional("candidate") {
        Some(value) => design_box(value)?,
        None => designopt_sso::trimming_bounding_box(samples.view())?,
    };
    trim_value(&trim_box(
        samples.view(),
        viable.view(),
        &read::<Vec<Vec<usize>>>(args.required("orders")?)?,
        &candidate,
        &trim_options(args.optional("options"))?,
    )?)
}
/// Return the same native default options used by box optimization.
fn defaults(_args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    options_value(&BoxSsoOptions::default())
}
/// Register real native box workflows and every documented callback option.
pub(super) fn register(registry: &mut Registry) {
    use ParamKind::*;
    for operation in const {
        [
            Operation {
                name: "box_sso_defaults",
                family: "sso_regions",
                doc: "Return unchanged native box defaults, including full greedy trimming.",
                params: &[],
                run: defaults,
            },
            Operation {
                name: "trim_box",
                family: "sso_regions",
                doc: "Greedily trim finite sample rows. Return candidate geometry, native measure, actual passes, completeness, and residual exclusions: the count residual_exclusions, the zero-based ascending rows residual_exclusion_indices, and all_requested_exclusions_removed (True when no requested exclusion row remains inside). Without a candidate (None), trimming starts from the bounding box of all sample rows.",
                params: &[
                    p("samples", RealArray),
                    p("viable", BoolArray),
                    p("orders", List),
                    o("candidate", Optional(&Object), "None"),
                    k("options", Optional(&Record), "None"),
                ],
                run: trim,
            },
            Operation {
                name: "optimize_box",
                family: "sso_regions",
                doc: "Run native grow/sample/evaluate/trim box optimization. Callbacks receive owned values. Progress True stops normally. Native termination never certifies global optimality or unsampled feasibility. evaluator_snapshot (default None) is called once as evaluator_snapshot(evaluator), after the input checks and before the first batch, and returns a plain value or None for the result key evaluator_snapshot. Each iteration record has evaluation_metadata: the metadata of its batch (DesignEvaluation metadata) when options.save_evaluation_metadata or the evaluation retention is true, else None. A trimmer receives [samples, viable, orders, candidate, options] and returns a trim_box result record; the run recounts residual_exclusions and residual_exclusion_indices for every trimmer, so these reply values are not used.",
                params: &[
                    p("evaluator", Any),
                    p("initial", Object),
                    p("domain", Object),
                    k("options", Optional(&Record), "None"),
                    k("seed", UInt, "0"),
                    k("progress", Optional(&Callback), "None"),
                    k("measure", Optional(&Callback), "None"),
                    k("sampler", Optional(&Callback), "None"),
                    k("trimmer", Optional(&Callback), "None"),
                    k("growth_adaptation", Optional(&Callback), "None"),
                    k("geometry_change", Optional(&Callback), "None"),
                    k("scorers", Optional(&Record), "None"),
                    k("ordering", Optional(&Callback), "None"),
                    k("leanness_ordering", Optional(&Callback), "None"),
                    k("evaluator_snapshot", Optional(&Callback), "None"),
                ],
                run: optimize,
            },
        ]
    } {
        registry
            .register_operation(operation)
            .expect("unique native box operation");
    }
}
