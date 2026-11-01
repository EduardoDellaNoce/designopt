//! Synchronous native lazy-query adapters for component rankings and whole trimming.
//!
//! Callback scopes replace Python generator requests. They expose native cached observations only.
//! A lazy unavailable observation returns `{value: None, status: native status}`.

use super::components::{layout, layout_value, prepared_regions, trim_value, trimming_options};
use super::evidence::to_value;
use super::regions::{region_values, regions_value};
use super::shared::*;
use crate::*;
use designopt_regions::RegionCut;
use designopt_sso::BoxOrdering;
use designopt_sso::component_strategies::*;
use ndarray::{Array1, ArrayView1};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Parse operation-wide native query caps. None leaves each cap disabled.
pub(super) fn strategy_limits(value: Option<&Value>) -> BridgeResult<ComponentStrategyLimits> {
    let mut limits = ComponentStrategyLimits::default();
    if let Some(value) = value {
        for (key, value) in value.as_record()? {
            match key.as_str() {
                "maximum_geometry_queries" => limits.maximum_geometry_queries = read(value)?,
                "maximum_membership_evaluations" => {
                    limits.maximum_membership_evaluations = read(value)?
                }
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown component strategy limit: {name}"
                    )));
                }
            }
        }
    }
    Ok(limits)
}
/// Keep optional whole-trimmer claims separate from native measured work and authoritative membership.
fn external_work(value: &Value) -> BridgeResult<ComponentExternalWork> {
    let mut work = ComponentExternalWork::default();
    for (key, value) in value.as_record()? {
        match key.as_str() {
            "passes_completed" => work.passes_completed = read(value)?,
            "candidates_evaluated" => work.candidates_evaluated = read(value)?,
            "search_complete" => work.search_complete = read(value)?,
            "provider_work" => work.provider_work = super::dynamic_regions::work(value)?,
            name => {
                return Err(BridgeError::invalid(format!(
                    "unknown component external work field: {name}"
                )));
            }
        }
    }
    Ok(work)
}
/// Parse proposed immutable geometry only. Native code supplies membership and containment evidence.
fn trimmer_output(value: &Value, latch: &FailureLatch) -> BridgeResult<ComponentTrimmerOutput> {
    for (key, _) in value.as_record()? {
        if !["candidate_regions", "work"].contains(&key.as_str()) {
            return Err(BridgeError::invalid(format!(
                "unknown component strategy field: {key}"
            )));
        }
    }
    let regions = region_values(required(value, "candidate_regions")?)?;
    latch.check()?;
    Ok(ComponentTrimmerOutput {
        candidate_regions: regions,
        work: value
            .field("work")?
            .map(external_work)
            .transpose()?
            .unwrap_or_default(),
    })
}
/// Copy a built-in result with owning region objects and actual optional external work.
fn output_value(value: &ComponentTrimmerOutput) -> BridgeResult<Value> {
    Ok(Value::Record(vec![
        (
            "candidate_regions".into(),
            regions_value(&value.candidate_regions),
        ),
        ("work".into(), to_value(&value.work)?),
    ]))
}
/// Copy prepared evidence, source geometry, layout, and orders. Controls and evaluators never cross the callback boundary.
fn request_value(request: &ComponentTrimmerRequest<'_>) -> BridgeResult<Value> {
    let input = request.input;
    Ok(Value::Record(vec![
        ("regions".into(), regions_value(input.regions)),
        ("layout".into(), layout_value(input.layout)),
        ("samples".into(), to_value(&input.samples.to_owned())?),
        ("acceptable".into(), to_value(&input.acceptable.to_owned())?),
        ("useful".into(), to_value(&input.useful.to_owned())?),
        ("scores".into(), to_value(&input.scores.to_owned())?),
        (
            "protected".into(),
            input
                .protected
                .map(|value| to_value(&value.to_owned()))
                .transpose()?
                .unwrap_or(Value::None),
        ),
        ("orders".into(), to_value(request.orders)?),
    ]))
}
/// Own one frozen native cut. This retains no diagnostic, work control, or lazy closure.
fn cut_value(cut: &RegionCut) -> Value {
    Value::Object(ObjectCell::new("ComponentStrategyCut", cut.clone()))
}
/// Copy count evidence without requesting any lazy measure.
fn cut_diagnostic(value: &ComponentCutDiagnostic<'_>) -> BridgeResult<Value> {
    Ok(Value::Record(vec![
        ("component".into(), to_value(&value.component)?),
        ("target".into(), to_value(&value.target)?),
        ("anchor".into(), to_value(&value.anchor)?),
        ("cut".into(), cut_value(value.cut)),
        ("viable_inside".into(), to_value(&value.viable_inside)?),
        ("excluded_inside".into(), to_value(&value.excluded_inside)?),
        (
            "excluded_removed".into(),
            to_value(&value.excluded_removed)?,
        ),
        (
            "nonexcluded_inside".into(),
            to_value(&value.nonexcluded_inside)?,
        ),
        (
            "component_viable_inside".into(),
            to_value(&value.component_viable_inside)?,
        ),
        (
            "component_excluded_removed".into(),
            to_value(&value.component_excluded_removed)?,
        ),
        (
            "component_nonexcluded_inside".into(),
            to_value(&value.component_nonexcluded_inside)?,
        ),
    ]))
}
/// Copy complete-pass geometry, cuts, and actual labels without triggering lazy measurement.
fn pass_diagnostic(value: &ComponentPassDiagnostic<'_>) -> BridgeResult<Value> {
    let cuts = value
        .cuts
        .iter()
        .map(|cut| {
            Ok(Value::Record(vec![
                ("component".into(), to_value(&cut.component)?),
                ("target".into(), to_value(&cut.target)?),
                ("anchor".into(), to_value(&cut.anchor)?),
                ("cut".into(), cut_value(&cut.cut)),
            ]))
        })
        .collect::<BridgeResult<Vec<_>>>()?;
    Ok(Value::Record(vec![
        ("pass_index".into(), to_value(&value.pass)?),
        ("anchor".into(), to_value(&value.anchor)?),
        ("viable_inside".into(), to_value(&value.viable_inside)?),
        ("excluded_inside".into(), to_value(&value.excluded_inside)?),
        (
            "nonexcluded_inside".into(),
            to_value(&value.nonexcluded_inside)?,
        ),
        ("is_inside".into(), to_value(&value.is_inside.to_owned())?),
        ("regions".into(), regions_value(value.regions)),
        ("cuts".into(), Value::List(cuts)),
    ]))
}
/// Preserve explicit native geometry unavailability as reply evidence instead of raising a callback failure.
fn measure_reply(result: ComponentStrategyResult<f64>) -> BridgeResult<Value> {
    match result {
        Ok(value) => Ok(Value::Record(vec![
            ("value".into(), Value::Real(value)),
            ("status".into(), Value::None),
        ])),
        Err(ComponentStrategyError::GeometryUnavailable(status)) => Ok(Value::Record(vec![
            ("value".into(), Value::None),
            ("status".into(), to_value(&status)?),
        ])),
        Err(ComponentStrategyError::Callback(error)) => Err(error.into()),
    }
}
/// Require None for a parameterless native lazy probe. Service arguments never use the operation envelope.
fn no_arguments(value: &Value) -> BridgeResult<()> {
    if !matches!(value, Value::None) {
        return Err(BridgeError::invalid(
            "this native component probe takes None",
        ));
    }
    Ok(())
}
/// Rank one cut/component with only explicitly requested cached native measures.
pub(super) fn cut_rank(
    callback: &CallbackRef,
    diagnostic: &mut ComponentCutDiagnostic<'_>,
    latch: &FailureLatch,
) -> ComponentStrategyResult<Vec<f64>> {
    let owned = cut_diagnostic(diagnostic).map_err(native_callback)?;
    let mut services = Services(|name: &str, args: &Value| {
        no_arguments(args)?;
        match name {
            "viable_volume" => measure_reply(diagnostic.viable_volume()),
            "component_measure" => measure_reply(diagnostic.component_measure()),
            "total_measure" => measure_reply(diagnostic.total_measure()),
            "weighted_measure" => measure_reply(diagnostic.weighted_measure()),
            _ => Err(BridgeError::invalid(
                "unknown lazy component measure request",
            )),
        }
    });
    let result = callback
        .call(
            &Value::List(vec![owned]),
            &mut CallScope::new(latch.clone(), Some(&mut services)),
        )
        .and_then(|value| vector(&value).map(|value| value.to_vec()));
    result.map_err(|error| {
        latch.capture(HostFailure::new(error.message.clone()));
        ComponentStrategyError::Callback(native_callback(error))
    })
}
/// Rank one complete pass using its own cached native viable volume or total measure.
pub(super) fn pass_rank(
    callback: &CallbackRef,
    diagnostic: &mut ComponentPassDiagnostic<'_>,
    latch: &FailureLatch,
) -> ComponentStrategyResult<Vec<f64>> {
    let owned = pass_diagnostic(diagnostic).map_err(native_callback)?;
    let mut services = Services(|name: &str, args: &Value| {
        no_arguments(args)?;
        match name {
            "viable_volume" => measure_reply(diagnostic.viable_volume()),
            "total_measure" => measure_reply(diagnostic.total_measure()),
            _ => Err(BridgeError::invalid(
                "a pass supports only viable_volume or total_measure",
            )),
        }
    });
    callback
        .call(
            &Value::List(vec![owned]),
            &mut CallScope::new(latch.clone(), Some(&mut services)),
        )
        .and_then(|value| vector(&value).map(|value| value.to_vec()))
        .map_err(|error| {
            latch.capture(HostFailure::new(error.message.clone()));
            ComponentStrategyError::Callback(native_callback(error))
        })
}
/// Host whole-trimming proposal adapter. Native postvalidation remains mandatory.
pub(super) struct HostWholeTrimmer {
    callback: CallbackRef,
    slot: LatchSlot,
    returned: Activation,
}
impl HostWholeTrimmer {
    /// Retain an owner-thread callback and the current outer failure latch.
    pub(super) fn new(
        value: &Value,
        slot: &LatchSlot,
        _context: &CallContext,
    ) -> BridgeResult<Self> {
        Ok(Self {
            callback: value.as_callback()?.clone(),
            slot: slot.clone(),
            returned: Activation::default(),
        })
    }
}
impl ComponentWholeTrimmer for HostWholeTrimmer {
    /// Run optional built-in delegation through the same native ledger, then parse proposed geometry and external facts.
    fn trim(
        &mut self,
        request: &ComponentTrimmerRequest<'_>,
        controls: &mut ComponentTrimmingControls<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> designopt_core::Result<ComponentTrimmerOutput> {
        let result: BridgeResult<ComponentTrimmerOutput> = (|| {
            let owned = request_value(request)?;
            let owned_controls = Value::Record(vec![
                ("options".into(), to_value(controls.options())?),
                ("limits".into(), to_value(controls.limits())?),
            ]);
            let seed = rng.next_u64();
            let latch = self.slot.latch();
            let mut services = Services(|name: &str, args: &Value| {
                no_arguments(args)?;
                if name != "run_builtin" {
                    return Err(BridgeError::invalid(
                        "whole trimmer supports only run_builtin requests",
                    ));
                }
                output_value(&controls.run_builtin(request, rng)?)
            });
            let value = self.callback.call(
                &Value::List(vec![owned, owned_controls, Value::UInt(seed)]),
                &mut CallScope::new(latch.clone(), Some(&mut services)),
            )?;
            let output = trimmer_output(&value, &latch)?;
            let context = CallContext {
                failure_latch: latch,
                warnings: Vec::new(),
            };
            for region in &output.candidate_regions {
                self.returned
                    .append(super::dynamic_regions::scoped(region, &context));
            }
            Ok(output)
        })();
        result.map_err(|error| {
            self.slot
                .latch()
                .capture(HostFailure::new(error.message.clone()));
            native_callback(error)
        })
    }
}
/// Run native qualified trimming with independent lazy rankers and optional whole-trimmer delegation.
fn trim(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let regions = prepared_regions(args.required("regions")?, context)?;
    let layout = layout(args.required("layout")?)?;
    let samples = matrix(args.required("samples")?)?;
    let acceptable: Array1<bool> = read(args.required("acceptable")?)?;
    let useful: Array1<bool> = read(args.required("useful")?)?;
    let scores = vector(args.required("scores")?)?;
    let protected: Option<Array1<bool>> = args.optional("protected").map(read).transpose()?;
    let latch = context.failure_latch.clone();
    let slot = LatchSlot::default();
    slot.activate(context);
    let cut = args
        .optional("cut_ranker")
        .map(|value| value.as_callback().cloned())
        .transpose()?;
    let component = args
        .optional("component_ranker")
        .map(|value| value.as_callback().cloned())
        .transpose()?;
    let pass = args
        .optional("pass_ranker")
        .map(|value| value.as_callback().cloned())
        .transpose()?;
    let ordering = args
        .optional("ordering")
        .map(|value| value.as_callback().cloned())
        .transpose()?;
    let mut whole = args
        .optional("trimmer")
        .map(|value| HostWholeTrimmer::new(value, &slot, context))
        .transpose()?;
    let mut cut_callback = |value: &mut ComponentCutDiagnostic<'_>| {
        cut_rank(cut.as_ref().expect("supplied cut ranker"), value, &latch)
    };
    let mut component_callback = |value: &mut ComponentCutDiagnostic<'_>| {
        cut_rank(
            component.as_ref().expect("supplied component ranker"),
            value,
            &latch,
        )
    };
    let mut pass_callback = |value: &mut ComponentPassDiagnostic<'_>| {
        pass_rank(pass.as_ref().expect("supplied pass ranker"), value, &latch)
    };
    let mut order = |scores: ArrayView1<'_, f64>| {
        to_value(&scores.to_owned())
            .and_then(|value| {
                slot.invoke(
                    ordering.as_ref().expect("supplied ordering callback"),
                    vec![value],
                )
            })
            .and_then(|value| read::<Vec<Vec<usize>>>(&value))
            .map_err(native_callback)
    };
    let mut strategies = ComponentTrimmingStrategies {
        trimmer: whole
            .as_mut()
            .map(|value| value as &mut dyn ComponentWholeTrimmer),
        rankings: ComponentRankingStrategies {
            cut: cut
                .as_ref()
                .map(|_| &mut cut_callback as &mut ComponentCutRanker<'_>),
            component: component
                .as_ref()
                .map(|_| &mut component_callback as &mut ComponentCutRanker<'_>),
            pass: pass
                .as_ref()
                .map(|_| &mut pass_callback as &mut ComponentPassRanker<'_>),
        },
        limits: strategy_limits(args.optional("limits"))?,
    };
    let input = ComponentTrimmingInput {
        regions: &regions,
        layout: &layout,
        samples: samples.view(),
        acceptable: acceptable.view(),
        useful: useful.view(),
        scores: scores.view(),
        protected: protected.as_ref().map(|value| value.view()),
    };
    let result = trim_components_with_strategies(
        input,
        &trimming_options(args.optional("options"))?,
        &mut ChaCha8Rng::seed_from_u64(default(args, "seed", 0u64)?),
        ordering
            .as_ref()
            .map(|_| &mut order as &mut dyn BoxOrdering),
        &mut strategies,
    );
    latch.check()?;
    let result = result?;
    let mut output = to_value(&result)?;
    set(
        &mut output,
        "trimming",
        result
            .trimming
            .as_ref()
            .map(trim_value)
            .transpose()?
            .unwrap_or(Value::None),
    )?;
    Ok(output)
}
/// Identify a cut variant without invoking a provider or geometry probe.
fn kind(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
    object.with::<RegionCut, _>(|value| {
        Ok(Value::Text(
            match value {
                RegionCut::Planar(_) => "planar",
                RegionCut::Corner(_) => "corner",
                RegionCut::Dynamic(_) => "dynamic",
            }
            .into(),
        ))
    })
}
/// Return a copied tagged cut description without a portable executable restoration claim.
fn description(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
    object.with::<RegionCut, _>(to_value)
}
/// Register native lazy strategy callbacks and opaque frozen cut objects.
pub(super) fn register(registry: &mut Registry) {
    use ParamKind::*;
    registry.register_operation(const { Operation{name:"trim_components_with_strategies",family:"sso_regions",doc:"Trim finite prepared evidence through native strategies and mandatory containment/membership validation. Cut scopes accept viable_volume, component_measure, total_measure, weighted_measure with None. Pass scopes accept viable_volume and total_measure. Whole-trimmer scopes accept run_builtin with None. Lazy replies retain value=None and native status when geometry is unavailable.",params:&[p("regions",List),p("layout",Object),p("samples",RealArray),p("acceptable",BoolArray),p("useful",BoolArray),p("scores",RealArray),k("protected",Optional(&BoolArray),"None"),k("options",Optional(&Record),"None"),k("seed",UInt,"0"),k("ordering",Optional(&Callback),"None"),k("trimmer",Optional(&Callback),"None"),k("cut_ranker",Optional(&Callback),"None"),k("component_ranker",Optional(&Callback),"None"),k("pass_ranker",Optional(&Callback),"None"),k("limits",Optional(&Record),"None")],run:trim} }).expect("unique component strategy operation");
    registry.register_class(const { Class{name:"ComponentStrategyCut",doc:"Opaque frozen native cut from ranking diagnostics. No diagnostic, control, or lazy closure is retained. No public constructor.",constructor: Option::None,methods:&[],getters:&[Getter{name:"kind",doc:"Native cut variant.",get:kind},Getter{name:"description",doc:"Copied tagged data-only native cut description.",get:description}]} }).expect("unique component strategy cut class");
}
