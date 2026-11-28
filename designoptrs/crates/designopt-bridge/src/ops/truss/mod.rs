//! Native sparse truss analysis and parametric truss batches.
//!
//! All numerical decisions remain in designopt-truss. Physical rejection stays distinct from input and
//! arithmetic failures: it has category `Evaluation` and the error detail `truss_rejection = true`.
//! The model assumes pin joints, small displacements, and axial linear elasticity.

use super::evidence::{array_value, to_value};
use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallScope, CallbackRef, Class, ErrorKind,
    FailureLatch, Getter, HostFailure, Method, ObjectCell, ObjectRef, Operation, Param, ParamKind,
    PlainValue, Registry, Value,
};
use designopt_core::parallel::WorkerCount;
use designopt_truss::{
    BarPropertyTrussStudyName, ConditionMethod, ElementValues, MaterialFeasibilityEstimator,
    MaterialProperty, ModulusFunction, MovableNodeProperties, MovableNodeTrussStudyName,
    NonfiniteMaterialPolicy, SampleElementValues, TrussAnalysisOptions, TrussAnalysisResult,
    TrussApplicationDefinition, TrussError, TrussEvaluationOptions, TrussGeometry,
    TrussMappingResult, TrussModel, TrussTopologyName, TubeMaterial, analyze_truss_with_options,
    bar_property_truss_study, evaluate_movable_node_truss_with_options,
    evaluate_truss_bar_properties_fixed_material_with_options,
    evaluate_truss_bar_properties_movable_nodes_with_options,
    evaluate_truss_bar_properties_with_options, movable_node_truss_study, prepare_truss_geometry,
    truss_topology, tube_section_properties, two_bar_definition,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

/// Keep physical rejection separate from input and arithmetic failures.
fn truss_error(error: TrussError) -> BridgeError {
    match error {
        TrussError::InvalidInput(message) => BridgeError::invalid(message),
        TrussError::Numerical(message) => BridgeError::new(ErrorKind::Numerical, message),
        TrussError::DesignRejected(message) => {
            let details = PlainValue::Record(vec![
                (
                    "schema".into(),
                    PlainValue::Text("designopt.error-details/1".into()),
                ),
                ("truss_rejection".into(), PlainValue::Bool(true)),
            ]);
            BridgeError::new(ErrorKind::Evaluation, message)
                .with_details(details)
                .unwrap_or_else(|error| error)
        }
    }
}

/// Read a real matrix with shape (rows, columns).
fn matrix(value: &Value) -> BridgeResult<Array2<f64>> {
    let (shape, data) = value.as_real_array()?;
    let [rows, columns] = shape else {
        return Err(BridgeError::invalid("expected a real matrix"));
    };
    Array2::from_shape_vec((*rows, *columns), data.to_vec())
        .map_err(|error| BridgeError::invalid(error.to_string()))
}

/// Read zero-based element endpoints from an index matrix with two columns or a list of pairs.
fn connectivity(value: &Value) -> BridgeResult<Array2<usize>> {
    if let Value::List(rows) = value {
        let mut data = Vec::with_capacity(rows.len() * 2);
        for row in rows {
            let pair = row.as_list()?;
            if pair.len() != 2 {
                return Err(BridgeError::invalid("each element needs two endpoints"));
            }
            data.push(pair[0].as_usize()?);
            data.push(pair[1].as_usize()?);
        }
        return Array2::from_shape_vec((rows.len(), 2), data)
            .map_err(|error| BridgeError::invalid(error.to_string()));
    }
    let (shape, data) = value.as_index_array()?;
    let [rows, columns] = shape else {
        return Err(BridgeError::invalid("connectivity needs two axes"));
    };
    let data = data
        .iter()
        .map(|&entry| {
            usize::try_from(entry).map_err(|_| BridgeError::invalid("node index is too large"))
        })
        .collect::<BridgeResult<Vec<_>>>()?;
    Array2::from_shape_vec((*rows, *columns), data)
        .map_err(|error| BridgeError::invalid(error.to_string()))
}

/// Read a scalar, one value per element, or a sample-by-element matrix.
fn sample_elements(value: &Value, name: &str) -> BridgeResult<SampleElementValues> {
    let Value::RealArray { shape, data } = value else {
        return Ok(SampleElementValues::Scalar(value.as_real()?));
    };
    match shape.as_slice() {
        [] => Ok(SampleElementValues::Scalar(data[0])),
        [_] => Ok(SampleElementValues::PerElement(Array1::from_vec(
            data.clone(),
        ))),
        [_, _] => Ok(SampleElementValues::PerDesign(matrix(value)?)),
        _ => Err(BridgeError::invalid(format!(
            "{name} needs a real scalar, element vector, or sample-by-element matrix"
        ))),
    }
}

/// Read a scalar or one value per element. A sample-by-element matrix is not valid here.
fn element_values(value: &Value, name: &str) -> BridgeResult<ElementValues> {
    match sample_elements(value, name)? {
        SampleElementValues::Scalar(value) => Ok(ElementValues::Scalar(value)),
        SampleElementValues::PerElement(value) => Ok(ElementValues::PerElement(value)),
        SampleElementValues::PerDesign(_) => Err(BridgeError::invalid(format!(
            "{name} needs a scalar or per-element vector"
        ))),
    }
}

/// Copy a checked native object of one exact type.
fn object<T: Clone + 'static>(value: &Value) -> BridgeResult<T> {
    value.as_object()?.with::<T, _>(|state| Ok(state.clone()))
}

/// Validate and own geometry, positive properties, finite loads, and numeric supports.
fn model_new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(Value::Object(ObjectCell::new(
        "TrussModel",
        TrussModel::new(
            matrix(args.required("node_positions")?)?,
            connectivity(args.required("connectivity")?)?,
            element_values(args.required("cross_section_areas")?, "cross_section_areas")?,
            element_values(args.required("young_moduli")?, "young_moduli")?,
            matrix(args.required("node_forces")?)?,
            matrix(args.required("prescribed_displacements")?)?,
        )
        .map_err(truss_error)?,
    )))
}

/// Reuse geometry and supports with new positive properties and finite nodal forces.
fn model_with_loads(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let areas = element_values(args.required("cross_section_areas")?, "cross_section_areas")?;
    let moduli = element_values(args.required("young_moduli")?, "young_moduli")?;
    let forces = matrix(args.required("node_forces")?)?;
    object.with::<TrussModel, _>(|model| {
        Ok(Value::Object(ObjectCell::new(
            "TrussModel",
            model
                .with_properties_and_loads(areas, moduli, forces)
                .map_err(truss_error)?,
        )))
    })
}

/// Return copied Cartesian node coordinates.
fn model_positions(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<TrussModel, _>(|model| to_value(model.node_positions()))
}

/// Return copied zero-based element endpoint pairs.
fn model_connectivity(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<TrussModel, _>(|model| to_value(model.connectivity()))
}

/// Prepare sparse geometric and support-rigidity evidence for one checked model.
/// The model is borrowed, not copied: preparation calls no host callback.
fn prepare(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let geometry = args
        .required("model")?
        .as_object()?
        .with::<TrussModel, _>(|model| prepare_truss_geometry(model).map_err(truss_error))?;
    Ok(Value::Object(ObjectCell::new("TrussGeometry", geometry)))
}

/// Read the optional condition method: `exact` (the default) or `hager-higham-estimate`.
/// Any other text is an input error.
fn condition_method(args: &Args) -> BridgeResult<ConditionMethod> {
    match args.optional("condition_method") {
        None => Ok(ConditionMethod::Exact),
        Some(value) => ConditionMethod::from_name(value.as_text()?).map_err(truss_error),
    }
}

/// Solve sparse supported linear equilibrium for a finite small-displacement truss.
/// Return displacements, reactions, tensile-positive forces, strains, stresses, and conditioning evidence.
/// `condition_method` selects exact conditions (the default) or Hager-Higham lower bounds; the
/// result names the method.
///
/// The model and the optional geometry are borrowed, not copied: the analysis calls no host callback.
/// The borrows keep the argument checks in the same order as copies would: model, geometry, options.
/// One object passed as both model and geometry uses the copying path. Its geometry type error then
/// stays the same, because a second borrow of one object would report Busy instead.
fn analyze(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let keep_diagnostics = || {
        args.optional("keep_diagnostics")
            .map(Value::as_bool)
            .transpose()
            .map(|value| value.unwrap_or(false))
    };
    let run = |model: &TrussModel, geometry: Option<&TrussGeometry>| {
        let options = TrussAnalysisOptions {
            keep_diagnostics: keep_diagnostics()?,
            condition_method: condition_method(args)?,
        };
        analyze_truss_with_options(model, geometry, &options).map_err(truss_error)
    };
    let model = args.required("model")?;
    let geometry = args.optional("geometry");
    let aliased = matches!(
        (model, geometry),
        (Value::Object(model), Some(Value::Object(geometry))) if ObjectRef::ptr_eq(model, geometry)
    );
    let result = if aliased {
        let model: TrussModel = object(model)?;
        let geometry = geometry.map(object::<TrussGeometry>).transpose()?;
        run(&model, geometry.as_ref())?
    } else {
        model
            .as_object()?
            .with::<TrussModel, _>(|model| match geometry {
                Some(geometry) => geometry
                    .as_object()?
                    .with::<TrussGeometry, _>(|geometry| run(model, Some(geometry))),
                None => run(model, None),
            })?
    };
    to_value(&result)
}

/// Validate matching nodal arrays, finite loads, support markers, and integer element endpoints.
fn definition_new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(Value::Object(ObjectCell::new(
        "TrussApplicationDefinition",
        TrussApplicationDefinition::new(
            matrix(args.required("node_positions")?)?,
            matrix(args.required("prescribed_displacements")?)?,
            matrix(args.required("node_forces")?)?,
            connectivity(args.required("connectivity")?)?,
        )
        .map_err(truss_error)?,
    )))
}

/// Return the planar two-bar teaching definition under a finite vertical load. A negative load acts downward.
fn two_bar(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(Value::Object(ObjectCell::new(
        "TrussApplicationDefinition",
        two_bar_definition(args.required("load")?.as_real()?).map_err(truss_error)?,
    )))
}

/// Return the displacement, mass, element stress, and buckling column names without evaluating designs.
fn performance_names(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let definition: TrussApplicationDefinition = object(args.required("definition")?)?;
    let normalized = args
        .optional("normalized_stress")
        .map(Value::as_bool)
        .transpose()?
        .unwrap_or(true);
    // The local-buckling form appends one local_buckling_ratio column per element.
    if args
        .optional("local_buckling")
        .map(Value::as_bool)
        .transpose()?
        .unwrap_or(false)
    {
        return to_value(
            &designopt_truss::truss_performance_names_with_local_buckling(&definition, normalized),
        );
    }
    to_value(&designopt_truss::truss_performance_names(
        &definition,
        normalized,
    ))
}

/// Host per-row material model. It receives copied modulus and density vectors and returns element-aligned deficits.
/// The native default of `estimate_batch` calls it once per design row.
struct HostMaterial<'a> {
    callback: &'a CallbackRef,
    latch: &'a FailureLatch,
}
impl MaterialFeasibilityEstimator for HostMaterial<'_> {
    /// Return one material deficit per element. A host failure stays in the operation latch.
    fn estimate(
        &mut self,
        modulus: ArrayView1<'_, f64>,
        density: ArrayView1<'_, f64>,
    ) -> TrussAnalysisResult<Array1<f64>> {
        let values = Value::List(vec![array_value(&modulus), array_value(&density)]);
        let result = self
            .callback
            .call(values, &mut CallScope::new(self.latch.clone(), None))
            .and_then(|value| {
                let (shape, data) = value.as_real_array()?;
                if shape.len() != 1 {
                    return Err(BridgeError::invalid("material deficits need one axis"));
                }
                Ok(Array1::from_vec(data.to_vec()))
            });
        result.map_err(|error| {
            self.latch.capture(HostFailure::new(error.message.clone()));
            TrussError::Numerical(error.message)
        })
    }
}

/// Host batch material model: one host call per evaluated batch.
/// It receives copied sample-by-element modulus and density matrices and returns a sample-by-element deficit matrix.
/// Native code checks the returned shape and that every deficit is finite.
struct HostMaterialBatch<'a> {
    callback: &'a CallbackRef,
    latch: &'a FailureLatch,
}
impl MaterialFeasibilityEstimator for HostMaterialBatch<'_> {
    /// Answer one design row as a single-row batch and return its deficit row.
    fn estimate(
        &mut self,
        modulus: ArrayView1<'_, f64>,
        density: ArrayView1<'_, f64>,
    ) -> TrussAnalysisResult<Array1<f64>> {
        let deficits =
            self.estimate_batch(modulus.insert_axis(Axis(0)), density.insert_axis(Axis(0)))?;
        if deficits.nrows() != 1 {
            return Err(TrussError::InvalidInput(
                "material estimator batch must return one finite deficit per sample and element"
                    .into(),
            ));
        }
        Ok(deficits.row(0).to_owned())
    }
    /// Send both matrices in one host call. A host failure stays in the operation latch.
    fn estimate_batch(
        &mut self,
        modulus: ArrayView2<'_, f64>,
        density: ArrayView2<'_, f64>,
    ) -> TrussAnalysisResult<Array2<f64>> {
        let values = Value::List(vec![array_value(&modulus), array_value(&density)]);
        let result = self
            .callback
            .call(values, &mut CallScope::new(self.latch.clone(), None))
            .and_then(|value| {
                let (shape, data) = value.as_real_array()?;
                let [rows, columns] = shape else {
                    return Err(BridgeError::invalid(
                        "batch material deficits need two axes (samples, elements)",
                    ));
                };
                Array2::from_shape_vec((*rows, *columns), data.to_vec())
                    .map_err(|error| BridgeError::invalid(error.to_string()))
            });
        result.map_err(|error| {
            self.latch.capture(HostFailure::new(error.message.clone()));
            TrussError::Numerical(error.message)
        })
    }
}

/// Read the optional per-row or batch material callback. The two forms have different signatures.
/// Supplying both is an input error.
fn material_estimator<'a>(
    args: &'a Args,
    latch: &'a FailureLatch,
) -> BridgeResult<Option<Box<dyn MaterialFeasibilityEstimator + 'a>>> {
    let per_row = args
        .optional("material_feasibility_estimator")
        .map(Value::as_callback)
        .transpose()?;
    let batch = args
        .optional("material_feasibility_estimator_batch")
        .map(Value::as_callback)
        .transpose()?;
    Ok(match (per_row, batch) {
        (Some(_), Some(_)) => {
            return Err(BridgeError::invalid(
                "supply material_feasibility_estimator or material_feasibility_estimator_batch, not both",
            ));
        }
        (Some(callback), None) => Some(Box::new(HostMaterial { callback, latch })),
        (None, Some(callback)) => Some(Box::new(HostMaterialBatch { callback, latch })),
        (None, None) => None,
    })
}

/// Copy measures, physical deficits, column names, and optional per-row evidence.
/// A rejected row holds positive infinity. An arithmetic failure raises an error instead.
fn mapping_value(result: TrussMappingResult) -> BridgeResult<Value> {
    let diagnostics = match result.diagnostics {
        Some(record) => {
            let responses = record
                .responses
                .iter()
                .map(to_value)
                .collect::<BridgeResult<Vec<_>>>()?;
            Value::Record(vec![
                (
                    "elapsed_seconds".into(),
                    Value::Real(record.elapsed_seconds),
                ),
                ("responses".into(), Value::List(responses)),
                (
                    "rejection_reasons".into(),
                    to_value(&record.rejection_reasons)?,
                ),
            ])
        }
        None => Value::None,
    };
    Ok(Value::Record(vec![
        ("performance".into(), to_value(&result.performance)?),
        (
            "physical_feasibility".into(),
            to_value(&result.physical_feasibility)?,
        ),
        (
            "performance_names".into(),
            to_value(&result.performance_names)?,
        ),
        ("diagnostics".into(), diagnostics),
    ]))
}

/// Read the shared diagnostic retention, thread, and condition options of the batch operations.
///
/// `keep_diagnostics` defaults to false. `workers`, the number of threads that solve the design
/// rows, defaults to one, the serial loop. Zero workers is an input error. The result does not
/// depend on the worker count. Callbacks always run on the calling thread. `condition_method`
/// defaults to `exact`; `hager-higham-estimate` gives lower bounds that save solves per row.
fn evaluation_options(args: &Args) -> BridgeResult<TrussEvaluationOptions> {
    let workers = match args.optional("workers") {
        None => WorkerCount::ONE,
        Some(value) => WorkerCount::new(value.as_usize()?)
            .ok_or_else(|| BridgeError::invalid("workers must be at least one"))?,
    };
    Ok(TrussEvaluationOptions {
        keep_diagnostics: args
            .optional("keep_diagnostics")
            .map(Value::as_bool)
            .transpose()?
            .unwrap_or(false),
        workers,
        condition_method: condition_method(args)?,
        ..Default::default()
    })
}

/// Evaluate radius, thickness, modulus, density, and yield-strength blocks. Each element has five design columns.
fn bar_properties(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let designs = matrix(args.required("designs")?)?;
    let definition: TrussApplicationDefinition = object(args.required("definition")?)?;
    let latch = context.failure_latch.clone();
    let mut estimator = material_estimator(args, &latch)?;
    let result = evaluate_truss_bar_properties_with_options(
        designs.view(),
        &definition,
        estimator
            .as_mut()
            .map(|value| &mut **value as &mut dyn MaterialFeasibilityEstimator),
        &material_evaluation_options(args)?,
    );
    latch.check()?;
    mapping_value(result.map_err(truss_error)?)
}

/// Evaluate radius, thickness, and modulus blocks with fixed density and yield strength.
fn fixed_material(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let designs = matrix(args.required("designs")?)?;
    let definition: TrussApplicationDefinition = object(args.required("definition")?)?;
    let density = sample_elements(args.required("density")?, "density")?;
    let strength = sample_elements(args.required("yield_strength")?, "yield_strength")?;
    let latch = context.failure_latch.clone();
    let mut estimator = material_estimator(args, &latch)?;
    let result = evaluate_truss_bar_properties_fixed_material_with_options(
        designs.view(),
        &definition,
        density,
        strength,
        estimator
            .as_mut()
            .map(|value| &mut **value as &mut dyn MaterialFeasibilityEstimator),
        &material_evaluation_options(args)?,
    );
    latch.check()?;
    mapping_value(result.map_err(truss_error)?)
}

/// Replace NaN position coordinates in node-row order and evaluate each movable-node truss independently.
fn movable(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let designs = matrix(args.required("designs")?)?;
    let definition: TrussApplicationDefinition = object(args.required("definition")?)?;
    let mut properties = MovableNodeProperties::new(
        element_values(args.required("cross_section_areas")?, "cross_section_areas")?,
        element_values(args.required("young_moduli")?, "young_moduli")?,
    );
    properties.density = args
        .optional("density")
        .map(|value| element_values(value, "density"))
        .transpose()?;
    properties.moments_of_inertia = args
        .optional("moments_of_inertia")
        .map(|value| element_values(value, "moments_of_inertia"))
        .transpose()?;
    mapping_value(
        evaluate_movable_node_truss_with_options(
            designs.view(),
            &definition,
            &properties,
            &evaluation_options(args)?,
        )
        .map_err(truss_error)?,
    )
}

/// Read `nonfinite_material_policy`: `raise` (default, an input error) or `reject` (an infeasible design).
fn material_policy(args: &Args) -> BridgeResult<NonfiniteMaterialPolicy> {
    match args.optional("nonfinite_material_policy") {
        None => Ok(NonfiniteMaterialPolicy::default()),
        Some(value) => NonfiniteMaterialPolicy::from_name(value.as_text()?).map_err(truss_error),
    }
}

/// Read the evaluation options of a material-callback batch operation, with its nonfinite material policy.
fn material_evaluation_options(args: &Args) -> BridgeResult<TrussEvaluationOptions> {
    Ok(TrussEvaluationOptions {
        nonfinite_material_policy: material_policy(args)?,
        ..evaluation_options(args)?
    })
}

/// Host modulus function of a movable-node tube: one call per batch, `(samples, elements)` modulus to the same shape.
struct HostModulus<'a> {
    callback: &'a CallbackRef,
    latch: &'a FailureLatch,
}
impl ModulusFunction for HostModulus<'_> {
    /// Send the modulus matrix and read a real matrix of the same shape. A host failure stays in the latch.
    fn evaluate(&mut self, modulus: ArrayView2<'_, f64>) -> TrussAnalysisResult<Array2<f64>> {
        let result = self
            .callback
            .call(
                Value::List(vec![array_value(&modulus)]),
                &mut CallScope::new(self.latch.clone(), None),
            )
            .and_then(|value| matrix(&value));
        result.map_err(|error| {
            self.latch.capture(HostFailure::new(error.message.clone()));
            TrussError::Numerical(error.message)
        })
    }
}

/// Read one tube material property: a host callback of the modulus, or a scalar, element vector, or sample matrix.
fn material_property<'a>(
    value: &'a Value,
    name: &str,
    latch: &'a FailureLatch,
    slot: &'a mut Option<HostModulus<'a>>,
) -> BridgeResult<MaterialProperty<'a>> {
    match value {
        Value::Callback(callback) => {
            let host = slot.insert(HostModulus { callback, latch });
            Ok(MaterialProperty::OfModulus(host))
        }
        _ => Ok(MaterialProperty::Values(sample_elements(value, name)?)),
    }
}

/// Evaluate radius, thickness, and modulus blocks plus movable node coordinates with a tube material.
fn movable_nodes(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let designs = matrix(args.required("designs")?)?;
    let definition: TrussApplicationDefinition = object(args.required("definition")?)?;
    let latch = context.failure_latch.clone();
    let (mut density_slot, mut strength_slot, mut poisson_slot) = (None, None, None);
    let mut material = TubeMaterial {
        density: material_property(
            args.required("density")?,
            "density",
            &latch,
            &mut density_slot,
        )?,
        yield_strength: material_property(
            args.required("yield_strength")?,
            "yield_strength",
            &latch,
            &mut strength_slot,
        )?,
        poisson_ratio: args
            .optional("poisson_ratio")
            .map(|value| material_property(value, "poisson_ratio", &latch, &mut poisson_slot))
            .transpose()?,
    };
    let mut estimator = material_estimator(args, &latch)?;
    let result = evaluate_truss_bar_properties_movable_nodes_with_options(
        designs.view(),
        &definition,
        &mut material,
        estimator
            .as_mut()
            .map(|value| &mut **value as &mut dyn MaterialFeasibilityEstimator),
        &material_evaluation_options(args)?,
    );
    latch.check()?;
    mapping_value(result.map_err(truss_error)?)
}

/// Return the area, the second moment of area, and the wall deficit of thin-walled tubes of any array shape.
fn tube_properties(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let read = |name: &str| -> BridgeResult<ndarray::ArrayD<f64>> {
        let (shape, data) = args.real_array(name)?;
        ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(shape), data.to_vec())
            .map_err(|error| BridgeError::invalid(error.to_string()))
    };
    let radius = read("radius")?;
    let thickness = read("thickness")?;
    let properties =
        tube_section_properties(radius.view(), thickness.view()).map_err(truss_error)?;
    Ok(Value::Record(vec![
        ("area".into(), array_value(&properties.area)),
        (
            "moment_of_inertia".into(),
            array_value(&properties.moment_of_inertia),
        ),
        (
            "geometry_deficit".into(),
            array_value(&properties.geometry_deficit),
        ),
    ]))
}

/// Own a truss definition object.
fn definition_value(definition: &TrussApplicationDefinition) -> Value {
    Value::Object(ObjectCell::new(
        "TrussApplicationDefinition",
        definition.clone(),
    ))
}
/// Copy an optional box as `[lower, upper]` real vectors, or None.
fn box_bounds(bounds: Option<&designopt_core::DesignBox>) -> Value {
    bounds.map_or(Value::None, |bounds| {
        Value::List(vec![
            array_value(bounds.lower()),
            array_value(bounds.upper()),
        ])
    })
}
/// Copy an optional camera position, or None.
fn camera(position: Option<[f64; 3]>) -> Value {
    position.map_or(Value::None, |position| {
        Value::List(position.iter().map(|value| Value::Real(*value)).collect())
    })
}

/// Return one built-in truss topology record by its name, matched under the choice-name rule of `designopt_core::choice_names`.
fn topology(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let name = TrussTopologyName::from_name(args.text("name")?).map_err(truss_error)?;
    let topology = truss_topology(name);
    Ok(Value::Record(vec![
        ("name".into(), Value::Text(topology.name.name().into())),
        ("definition".into(), definition_value(&topology.definition)),
        (
            "initial_design".into(),
            array_value(&topology.initial_design),
        ),
        (
            "design_space".into(),
            box_bounds(topology.design_space.as_ref()),
        ),
        (
            "figure_size_multiplier".into(),
            Value::Real(topology.figure_size_multiplier),
        ),
        ("camera_position".into(), camera(topology.camera_position)),
    ]))
}

/// Return one built-in bar-property study record by its name, matched under the choice-name rule of `designopt_core::choice_names`.
fn bar_study(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let name = BarPropertyTrussStudyName::from_name(args.text("name")?).map_err(truss_error)?;
    let study = bar_property_truss_study(name);
    Ok(Value::Record(vec![
        ("name".into(), Value::Text(study.name.name().into())),
        ("definition".into(), definition_value(&study.definition)),
        (
            "maximum_iterations_per_phase".into(),
            Value::UInt(study.maximum_iterations_per_phase as u64),
        ),
        ("growth_rate".into(), Value::Real(study.growth_rate)),
        (
            "trimming_passes".into(),
            Value::Text(study.trimming_passes.into()),
        ),
    ]))
}

/// Return one built-in movable-node study record by its name, matched under the choice-name rule of `designopt_core::choice_names`; the units form one
/// record.
fn movable_study(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let name = MovableNodeTrussStudyName::from_name(args.text("name")?).map_err(truss_error)?;
    let study = movable_node_truss_study(name);
    let count = |value: usize| Value::UInt(value as u64);
    Ok(Value::Record(vec![
        ("name".into(), Value::Text(study.name.name().into())),
        ("definition".into(), definition_value(&study.definition)),
        (
            "cross_section_area".into(),
            Value::Real(study.cross_section_area),
        ),
        ("young_modulus".into(), Value::Real(study.young_modulus)),
        ("density".into(), Value::Real(study.density)),
        ("units".into(), to_value(&study.units)?),
        ("initial_design".into(), array_value(&study.initial_design)),
        (
            "displacement_design_space".into(),
            box_bounds(Some(&study.displacement_design_space)),
        ),
        (
            "mass_design_space".into(),
            box_bounds(Some(&study.mass_design_space)),
        ),
        ("number_samples".into(), count(study.number_samples)),
        (
            "displacement_maximum_iterations_per_phase".into(),
            count(study.displacement_maximum_iterations_per_phase),
        ),
        (
            "mass_maximum_iterations_per_phase".into(),
            count(study.mass_maximum_iterations_per_phase),
        ),
        (
            "displacement_and_mass_maximum_iterations_per_phase".into(),
            count(study.displacement_and_mass_maximum_iterations_per_phase),
        ),
        (
            "displacement_growth_rate".into(),
            Value::Real(study.displacement_growth_rate),
        ),
        (
            "mass_growth_rate".into(),
            Value::Real(study.mass_growth_rate),
        ),
        (
            "trimming_passes".into(),
            Value::Text(study.trimming_passes.into()),
        ),
        ("random_truss_count".into(), count(study.random_truss_count)),
        ("camera_position".into(), camera(study.camera_position)),
        (
            "figure_size_multiplier".into(),
            Value::Real(study.figure_size_multiplier),
        ),
    ]))
}

/// Return a list of canonical names.
fn names(values: impl Iterator<Item = &'static str>) -> Value {
    Value::List(values.map(|name| Value::Text(name.into())).collect())
}
/// Build a required parameter.
const fn required(name: &'static str, kind: ParamKind) -> Param {
    Param {
        name,
        kind,
        required: true,
        keyword_only: false,
        default_doc: None,
    }
}

/// Build an optional keyword parameter with its documented default.
const fn keyword(name: &'static str, kind: ParamKind, doc: &'static str) -> Param {
    Param {
        name,
        kind,
        required: false,
        keyword_only: true,
        default_doc: Some(doc),
    }
}

/// Register truss models, prepared geometry, analysis, and parametric batches.
pub(crate) fn register(registry: &mut Registry) {
    use ParamKind::*;
    registry
        .register_class(const {
            Class {
                name: "TrussModel",
                doc: "Finite pin-jointed small-displacement truss. Finite prescribed displacements fix coordinates; NaN marks free coordinates.",
                constructor: Some(Operation {
                    name: "TrussModel",
                    family: "truss",
                    doc: "Validate geometry, positive properties, finite loads, and numeric supports. Arrays have shape (nodes, dimension). Connectivity is zero-based.",
                    params: &[
                        required("node_positions", RealArray),
                        required("connectivity", Any),
                        required("cross_section_areas", Any),
                        required("young_moduli", Any),
                        required("node_forces", RealArray),
                        required("prescribed_displacements", RealArray),
                    ],
                    run: model_new,
                }),
                methods: &[Method {
                    name: "with_properties_and_loads",
                    doc: "Reuse geometry and supports with new positive properties and finite nodal forces.",
                    params: &[
                        required("cross_section_areas", Any),
                        required("young_moduli", Any),
                        required("node_forces", RealArray),
                    ],
                    run: model_with_loads,
                }],
                getters: &[
                    Getter {
                        name: "node_positions",
                        doc: "Copied Cartesian node coordinates.",
                        get: model_positions,
                    },
                    Getter {
                        name: "connectivity",
                        doc: "Copied zero-based element endpoint pairs.",
                        get: model_connectivity,
                    },
                ],
            }
        })
        .expect("unique truss model class");
    registry
        .register_class(const {
            Class {
                name: "TrussGeometry",
                doc: "Prepared geometry and support-rigidity evidence for matching models. Factory: prepare_truss_geometry.",
                constructor: Option::None,
                methods: &[],
                getters: &[],
            }
        })
        .expect("unique truss geometry class");
    registry
        .register_class(const {
            Class {
                name: "TrussApplicationDefinition",
                doc: "Shared geometry, supports, loads, and connectivity for parametric truss batches. A NaN position marks a movable coordinate.",
                constructor: Some(Operation {
                    name: "TrussApplicationDefinition",
                    family: "truss",
                    doc: "Validate matching nodal arrays, finite loads, support markers, and integer element endpoints.",
                    params: &[
                        required("node_positions", RealArray),
                        required("prescribed_displacements", RealArray),
                        required("node_forces", RealArray),
                        required("connectivity", Any),
                    ],
                    run: definition_new,
                }),
                methods: &[],
                getters: &[],
            }
        })
        .expect("unique truss definition class");
    for operation in const {
        [
            Operation {
                name: "prepare_truss_geometry",
                family: "truss",
                doc: "Prepare sparse geometric and support-rigidity evidence for one checked model. Each analysis still builds its own stiffness.",
                params: &[required("model", Object)],
                run: prepare,
            },
            Operation {
                name: "analyze_truss",
                family: "truss",
                doc: "Solve sparse linear equilibrium. A rejected design raises an Evaluation error with details truss_rejection. Input and arithmetic failures have other categories. condition_method is exact (default) or hager-higham-estimate, a lower bound from at most 10 solves per condition number that can change the rank rejection and the warning near their thresholds; the result names the method.",
                params: &[
                    required("model", Object),
                    keyword("geometry", Optional(&Object), "None"),
                    keyword("keep_diagnostics", Bool, "false"),
                    keyword("condition_method", Text, "exact"),
                ],
                run: analyze,
            },
            Operation {
                name: "two_bar_definition",
                family: "truss",
                doc: "Return the planar two-bar definition. Fixed nodes are (0,0) and (0,1). The free node is (1,0.5). A negative load acts downward.",
                params: &[required("load", Real)],
                run: two_bar,
            },
            Operation {
                name: "truss_performance_names",
                family: "truss",
                doc: "Return displacement, mass, stress, and buckling column names without evaluating designs. local_buckling (default false) appends one local_buckling_ratio[e] column per element, the columns of the movable-node tube evaluation.",
                params: &[
                    required("definition", Object),
                    keyword("normalized_stress", Bool, "true"),
                    keyword("local_buckling", Bool, "false"),
                ],
                run: performance_names,
            },
            Operation {
                name: "evaluate_truss_bar_properties_movable_nodes",
                family: "truss",
                doc: "Evaluate radius, thickness, and modulus blocks followed by the movable node coordinates, shape (samples, 3*elements + movable coordinates), with tube sections. density, yield_strength, and the optional poisson_ratio are a scalar, an element vector, a sample-by-element matrix, or a host callback modulus_matrix -> matrix of the same shape (one call per batch). With poisson_ratio the columns include the local buckling ratios. The material callback forms are those of evaluate_truss_bar_properties. nonfinite_material_policy raise (default) fails on a nonfinite material deficit; reject marks the design infeasible.",
                params: &[
                    required("designs", RealArray),
                    required("definition", Object),
                    required("density", Any),
                    required("yield_strength", Any),
                    keyword("poisson_ratio", Any, "None"),
                    keyword(
                        "material_feasibility_estimator",
                        Optional(&Callback),
                        "None",
                    ),
                    keyword(
                        "material_feasibility_estimator_batch",
                        Optional(&Callback),
                        "None",
                    ),
                    keyword("keep_diagnostics", Bool, "false"),
                    keyword("workers", UInt, "1"),
                    keyword("condition_method", Text, "exact"),
                    keyword("nonfinite_material_policy", Text, "raise"),
                ],
                run: movable_nodes,
            },
            Operation {
                name: "tube_section_properties",
                family: "truss",
                doc: "Return {area, moment_of_inertia, geometry_deficit} of thin-walled tubes from radius and thickness arrays of one equal shape. The deficit is thickness - radius, positive infinity for a radius or thickness that is not positive and finite; a positive deficit marks an infeasible wall.",
                params: &[
                    required("radius", RealArray),
                    required("thickness", RealArray),
                ],
                run: tube_properties,
            },
            Operation {
                name: "truss_topology",
                family: "truss",
                doc: "Return the built-in topology record {name, definition, initial_design, design_space ([lower, upper] or None), figure_size_multiplier, camera_position (or None)} of a name of truss_topology_names (choice-name rule).",
                params: &[required("name", Text)],
                run: topology,
            },
            Operation {
                name: "bar_property_truss_study",
                family: "truss",
                doc: "Return the built-in bar-property study record {name, definition, maximum_iterations_per_phase, growth_rate, trimming_passes} of a name of bar_property_truss_study_names (choice-name rule).",
                params: &[required("name", Text)],
                run: bar_study,
            },
            Operation {
                name: "movable_node_truss_study",
                family: "truss",
                doc: "Return the built-in movable-node study record of a name of movable_node_truss_study_names (choice-name rule): definition, cross_section_area, young_modulus, density, units (a record of unit names), initial_design, the displacement and mass design spaces ([lower, upper]), number_samples, the iteration limits and growth rates per study phase, trimming_passes, random_truss_count, camera_position, and figure_size_multiplier.",
                params: &[required("name", Text)],
                run: movable_study,
            },
            Operation {
                name: "truss_topology_names",
                family: "truss",
                doc: "Return the canonical names of the built-in truss topologies.",
                params: &[],
                run: |_, _| Ok(names(TrussTopologyName::ALL.iter().map(|name| name.name()))),
            },
            Operation {
                name: "bar_property_truss_study_names",
                family: "truss",
                doc: "Return the canonical names of the built-in bar-property truss studies.",
                params: &[],
                run: |_, _| {
                    Ok(names(
                        BarPropertyTrussStudyName::ALL
                            .iter()
                            .map(|name| name.name()),
                    ))
                },
            },
            Operation {
                name: "movable_node_truss_study_names",
                family: "truss",
                doc: "Return the canonical names of the built-in movable-node truss studies.",
                params: &[],
                run: |_, _| {
                    Ok(names(
                        MovableNodeTrussStudyName::ALL
                            .iter()
                            .map(|name| name.name()),
                    ))
                },
            },
            Operation {
                name: "evaluate_truss_bar_properties",
                family: "truss",
                doc: "Evaluate positive radius, thickness, modulus, density, and yield-strength blocks with shape (samples, 5*elements). A rejected row holds positive infinity. A material callback is either per row, (modulus_row, density_row) -> deficit_row, or batch, (modulus_matrix, density_matrix) -> deficit_matrix of shape (samples, elements), called once per batch. Supply at most one form. workers sets the threads of the row solves; the result does not depend on it. condition_method is that of analyze_truss.",
                params: &[
                    required("designs", RealArray),
                    required("definition", Object),
                    keyword(
                        "material_feasibility_estimator",
                        Optional(&Callback),
                        "None",
                    ),
                    keyword(
                        "material_feasibility_estimator_batch",
                        Optional(&Callback),
                        "None",
                    ),
                    keyword("keep_diagnostics", Bool, "false"),
                    keyword("workers", UInt, "1"),
                    keyword("condition_method", Text, "exact"),
                    keyword("nonfinite_material_policy", Text, "raise"),
                ],
                run: bar_properties,
            },
            Operation {
                name: "evaluate_truss_bar_properties_fixed_material",
                family: "truss",
                doc: "Evaluate positive radius, thickness, and modulus blocks with shape (samples, 3*elements) and fixed density and yield strength. The material callback forms are those of evaluate_truss_bar_properties. workers sets the threads of the row solves; the result does not depend on it. condition_method is that of analyze_truss.",
                params: &[
                    required("designs", RealArray),
                    required("definition", Object),
                    required("density", Any),
                    required("yield_strength", Any),
                    keyword(
                        "material_feasibility_estimator",
                        Optional(&Callback),
                        "None",
                    ),
                    keyword(
                        "material_feasibility_estimator_batch",
                        Optional(&Callback),
                        "None",
                    ),
                    keyword("keep_diagnostics", Bool, "false"),
                    keyword("workers", UInt, "1"),
                    keyword("condition_method", Text, "exact"),
                    keyword("nonfinite_material_policy", Text, "raise"),
                ],
                run: fixed_material,
            },
            Operation {
                name: "evaluate_movable_node_truss",
                family: "truss",
                doc: "Replace NaN positions by design columns in node-row order. Density adds mass. Second moments of area add Euler ratios for straight elastic pinned bars. workers sets the threads of the row solves; the result does not depend on it. condition_method is that of analyze_truss.",
                params: &[
                    required("designs", RealArray),
                    required("definition", Object),
                    required("cross_section_areas", Any),
                    required("young_moduli", Any),
                    keyword("density", Any, "None"),
                    keyword("moments_of_inertia", Any, "None"),
                    keyword("keep_diagnostics", Bool, "false"),
                    keyword("workers", UInt, "1"),
                    keyword("condition_method", Text, "exact"),
                ],
                run: movable,
            },
        ]
    } {
        registry
            .register_operation(operation)
            .expect("unique truss operation");
    }
}
