//! Native convex hulls of point sets: facets, facet normals, and two membership tests.
//!
//! Every geometric decision stays in `designopt_regions::point_hull`. Point matrices hold one point per row.

use super::regions::{geometry_options, region_error};
use super::shared::*;
use crate::ops::evidence::{array_value, to_value};
use crate::*;
use designopt_core::DeficitScore;
use designopt_regions::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// Read a matrix of zero-based row indices, one facet per row.
fn index_matrix(value: &Value) -> BridgeResult<Array2<usize>> {
    let (shape, data) = value.as_index_array()?;
    if shape.len() != 2 {
        return Err(BridgeError::invalid(
            "facet_indices must be a two-dimensional index array",
        ));
    }
    let data = data
        .iter()
        .map(|index| {
            usize::try_from(*index).map_err(|_| BridgeError::invalid("index exceeds usize"))
        })
        .collect::<BridgeResult<Vec<_>>>()?;
    Array2::from_shape_vec((shape[0], shape[1]), data)
        .map_err(|e| BridgeError::invalid(e.to_string()))
}

/// Read the facet-membership options `{tolerance, facet_offset, coordinate_range, scoring, membership_batch_size}`.
///
/// `scoring` is the region scoring record (`enabled`, `weights`, `score_good`, `score_bad`). Native validation
/// checks the domains and the combination of an explicit tolerance with `coordinate_range`.
fn facet_options(dictionary: Option<&Value>) -> BridgeResult<FacetMembershipOptions> {
    let mut options = FacetMembershipOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "tolerance" => options.tolerance = read(value)?,
                "facet_offset" => options.facet_offset = read(value)?,
                "coordinate_range" => options.coordinate_range = read(value)?,
                "scoring" => options.scoring = super::regions::scoring_options(Some(value), false)?,
                "membership_batch_size" => options.membership_batch_size = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown facet membership option: {name}"
                    )));
                }
            }
        }
    }
    options.validate().map_err(region_error)?;
    Ok(options)
}

/// Read the linear-program membership options `{tolerance, hull_vertices_only}`.
fn program_options(dictionary: Option<&Value>) -> BridgeResult<LinearProgrammingMembershipOptions> {
    let mut options = LinearProgrammingMembershipOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "tolerance" => options.tolerance = read(value)?,
                "hull_vertices_only" => options.hull_vertices_only = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown linear-program membership option: {name}"
                    )));
                }
            }
        }
    }
    options.validate().map_err(region_error)?;
    Ok(options)
}

/// Host variant scorer of the facet test: `[deficits, weights]` returns one finite score per row.
struct HostScorer {
    callback: CallbackRef,
    latch: FailureLatch,
}
impl DeficitScore for HostScorer {
    /// Copy the selected deficits and the expanded weights, and read one real score per row.
    fn score(
        &mut self,
        deficits: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> designopt_core::Result<Array1<f64>> {
        invoke(
            &self.callback,
            vec![array_value(&deficits), array_value(&weights)],
            &self.latch,
        )
        .and_then(|value| vector(&value))
        .map_err(|error| {
            self.latch.capture(HostFailure::new(error.message.clone()));
            native_callback(error)
        })
    }
}

/// Return the facets and the measure of the convex hull of finite point rows.
fn hull(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let points = matrix(args.required("points")?)?;
    let policy = geometry_options(args.optional("geometry"))?;
    to_value(&compute_convex_hull(points.view(), &policy).map_err(region_error)?)
}
/// Read the optional `face_point_preference` keyword: `center` (default) or `vertex`.
///
/// Output: the native reference-point choice of a facet. Errors: `InvalidInput("face_point_preference must
/// be center or vertex")` for another text, and a type error for a value that is not text.
fn face_point_preference(args: &Args) -> BridgeResult<FacePointPreference> {
    let name = default(args, "face_point_preference", String::from("center"))?;
    FacePointPreference::from_name(&name)
        .ok_or_else(|| BridgeError::invalid("face_point_preference must be center or vertex"))
}
/// Return one reference point and one unit normal per facet.
fn references(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let vertices = matrix(args.required("facet_vertices")?)?;
    let indices = index_matrix(args.required("facet_indices")?)?;
    let preference = face_point_preference(args)?;
    to_value(
        &find_facet_reference_point_normal(vertices.view(), indices.view(), preference)
            .map_err(region_error)?,
    )
}
/// Return the hull facets with reference points, inward unit normals, and outward plane shifts.
///
/// `face_point_preference` selects the reference point of each facet: its center (default) or its first
/// indexed vertex. The normals, the facet indices, and the measure do not depend on it; the reference points,
/// the offsets, and the labels of queries within the rounding allowance of a facet plane can.
fn inward(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let points = matrix(args.required("points")?)?;
    let policy = geometry_options(args.optional("geometry"))?;
    let preference = face_point_preference(args)?;
    to_value(
        &find_convex_hull_facet_normal_inside(points.view(), preference, &policy)
            .map_err(region_error)?,
    )
}
/// Classify query rows against facet planes; optional host variant scorers replace the built-in score.
fn facet_membership(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let points = matrix(args.required("facet_points")?)?;
    let normals = matrix(args.required("inward_normals")?)?;
    let queries = matrix(args.required("query_points")?)?;
    let options = facet_options(args.optional("options"))?;
    let host = |name: &str| -> BridgeResult<Option<HostScorer>> {
        Ok(args
            .optional(name)
            .map(Value::as_callback)
            .transpose()?
            .map(|callback| HostScorer {
                callback: callback.clone(),
                latch: context.failure_latch.clone(),
            }))
    };
    let mut good = host("variant_good")?;
    let mut bad = host("variant_bad")?;
    let result = is_in_convex_hull_with_facet_normal_with_callbacks(
        points.view(),
        normals.view(),
        queries.view(),
        &options,
        good.as_mut().map(|scorer| scorer as &mut dyn DeficitScore),
        bad.as_mut().map(|scorer| scorer as &mut dyn DeficitScore),
    );
    context.failure_latch.check()?;
    to_value(&result.map_err(region_error)?)
}
/// Classify query rows by one feasibility linear program per row over the hull points.
fn program_membership(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let hull_points = matrix(args.required("hull_points")?)?;
    let queries = matrix(args.required("query_points")?)?;
    let options = program_options(args.optional("options"))?;
    let policy = geometry_options(args.optional("geometry"))?;
    to_value(
        &is_in_convex_hull_linear_programming(
            hull_points.view(),
            queries.view(),
            &options,
            &policy,
        )
        .map_err(region_error)?,
    )
}

/// Register the point-hull operations of the regions family.
pub(super) fn register(registry: &mut Registry) {
    use ParamKind::*;
    for operation in const {
        [
            Operation {
                name: "compute_convex_hull",
                family: "sso_regions",
                doc: "Return {facet_indices, measure} of the convex hull of finite point rows: zero-based row indices, one facet per row, and the hull measure in [0, +inf]. geometry.maximum_facets limits the live facets.",
                params: &[
                    p("points", RealArray),
                    k("geometry", Optional(&Record), "None"),
                ],
                run: hull,
            },
            Operation {
                name: "find_facet_reference_point_normal",
                family: "sso_regions",
                doc: "Return {reference_points, normals}: one point (the facet center, or with face_point_preference=vertex its first vertex) and one unit normal of arbitrary sign per facet of facet_vertices and the index matrix facet_indices.",
                params: &[
                    p("facet_vertices", RealArray),
                    p("facet_indices", IndexArray),
                    k("face_point_preference", Text, "center"),
                ],
                run: references,
            },
            Operation {
                name: "find_convex_hull_facet_normal_inside",
                family: "sso_regions",
                doc: "Return {facet_points, inward_normals, facet_indices, measure, facet_offsets}: the facet reference points, inward unit normals, the facets, the hull measure, and the nonnegative outward plane shift of each facet (rounding level for a valid hull). face_point_preference=center (default) gives the facet centers; vertex gives the first indexed vertex of each facet, the row points[facet_indices[f, 0]], so each plane passes exactly through an input row. The normals, facets, and measure do not depend on the choice; the offsets and the automatic membership tolerance use the reference points, so labels can differ only for queries within the rounding allowance of a facet plane.",
                params: &[
                    p("points", RealArray),
                    k("geometry", Optional(&Record), "None"),
                    k("face_point_preference", Text, "center"),
                ],
                run: inward,
            },
            Operation {
                name: "is_in_convex_hull_with_facet_normal",
                family: "sso_regions",
                doc: "Classify query rows against inward facet planes. Return the region classification {is_inside, score, ...}. options: tolerance (None: automatic), facet_offset, coordinate_range (automatic tolerance only), scoring (region scoring record), membership_batch_size (None: one block). variant_good and variant_bad are optional host scorers [deficits, weights] -> one finite score per row; they need scoring.enabled.",
                params: &[
                    p("facet_points", RealArray),
                    p("inward_normals", RealArray),
                    p("query_points", RealArray),
                    k("options", Optional(&Record), "None"),
                    k("variant_good", Optional(&Callback), "None"),
                    k("variant_bad", Optional(&Callback), "None"),
                ],
                run: facet_membership,
            },
            Operation {
                name: "is_in_convex_hull_linear_programming",
                family: "sso_regions",
                doc: "Classify query rows with one feasibility linear program per row over the hull points. Return {is_inside, score, linear_programs, pivots, elapsed_seconds}; a NaN score is inconclusive and does not prove that the row is outside. options: tolerance (default 1e-9) and hull_vertices_only (default false; faster, but labels within the tolerance of the boundary can change). geometry holds the pivot cap.",
                params: &[
                    p("hull_points", RealArray),
                    p("query_points", RealArray),
                    k("options", Optional(&Record), "None"),
                    k("geometry", Optional(&Record), "None"),
                ],
                run: program_membership,
            },
        ]
    } {
        registry
            .register_operation(operation)
            .expect("unique point-hull operation");
    }
}
