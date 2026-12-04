//! Bind `CandidateRegion`, region sampling and measure, trimming proposals, and the region record
//! converter.

use super::dynamic_regions::finish;
use super::scalars::checked_extract;
use super::{BooleanArray1, PyDesignBox, RealArray1, RealArray2};
use designopt_regions::*;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Map a region error: invalid input to `ValueError`, everything else to `RuntimeError` with its
/// status attribute.
pub(super) fn region_error(error: RegionError) -> PyErr {
    match error {
        RegionError::InvalidInput(message) => PyValueError::new_err(message),
        RegionError::CallbackFailure { operation, message } => {
            let error = PyRuntimeError::new_err(message);
            Python::attach(|py| {
                let _ = error.value(py).setattr("region_operation", operation);
            });
            error
        }
        RegionError::GeometryUnavailable { status, message } => {
            let error = PyRuntimeError::new_err(message);
            Python::attach(|py| {
                let _ = error
                    .value(py)
                    .setattr("geometry_status", to_python(py, &status).ok());
            });
            error
        }
        // A sampling limit reports the `work-limit` status; its counts stay in the message.
        error @ RegionError::SamplingLimit { .. } => {
            let error = PyRuntimeError::new_err(error.to_string());
            Python::attach(|py| {
                let _ = error.value(py).setattr("geometry_status", "work-limit");
            });
            error
        }
    }
}

/// Parse the geometry work mapping that `CandidateRegion` documents.
pub(super) fn geometry_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<GeometryWorkPolicy> {
    let mut options = GeometryWorkPolicy::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "precision_digits" => options.precision_digits = checked_extract(&value)?,
                "maximum_combinations" => options.maximum_combinations = checked_extract(&value)?,
                "planar_vertex_method" => {
                    options.planar_vertex_method =
                        designopt_regions::PlanarVertexMethod::parse(&value.extract::<String>()?)
                            .map_err(region_error)?
                }
                "maximum_facets" => options.maximum_facets = checked_extract(&value)?,
                "maximum_cells" => options.maximum_cells = checked_extract(&value)?,
                "maximum_linear_programs" => {
                    options.maximum_linear_programs = checked_extract(&value)?
                }
                "maximum_linear_program_iterations" => {
                    options.maximum_linear_program_iterations = checked_extract(&value)?
                }
                // A real in [1e-10, 1e-3]; `validate` checks it.
                "linear_program_tolerance" => {
                    options.linear_program_tolerance = checked_extract(&value)?
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown geometry option: {name}"
                    )));
                }
            }
        }
    }
    options.validate().map_err(region_error)?;
    Ok(options)
}

/// Parse the rejection-sampling mapping of `sample_region`; omitted keys keep the native defaults.
pub(super) fn sampling_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<RegionSamplingOptions> {
    let mut options = RegionSamplingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "maximum_evaluations" => options.maximum_evaluations = checked_extract(&value)?,
                "maximum_batches" => options.maximum_batches = checked_extract(&value)?,
                "maximum_refill_batch_size" => {
                    options.maximum_refill_batch_size = checked_extract(&value)?
                }
                "adaptive_batch_size" => options.adaptive_batch_size = checked_extract(&value)?,
                "maximum_padding" => options.maximum_padding = checked_extract(&value)?,
                "retain_history" => options.retain_history = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown sampling option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Parse the `options` mapping of `estimate_region_measure`; omitted keys keep the native defaults.
pub(super) fn measure_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<MeasureOptions> {
    let mut options = MeasureOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "number_samples" => options.number_samples = checked_extract(&value)?,
                "seed" => options.seed = checked_extract(&value)?,
                "confidence_level" => options.confidence_level = checked_extract(&value)?,
                "refresh" => options.refresh = checked_extract(&value)?,
                "prefer_exact" => options.prefer_exact = checked_extract(&value)?,
                "maximum_membership_rows" => {
                    options.maximum_membership_rows = checked_extract(&value)?
                }
                // A positive row count of one membership call, or None for one batch; 0 is a native
                // input error.
                "evaluation_batch_size" => options.evaluation_batch_size = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown measure option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Parse the scoring mapping that `CandidateRegion` documents; `enabled` is the initial switch.
pub(super) fn scoring_options(
    dictionary: Option<&Bound<'_, PyDict>>,
    enabled: bool,
) -> PyResult<RegionScoringOptions> {
    let mut options = RegionScoringOptions {
        enabled,
        ..Default::default()
    };
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "enabled" => options.enabled = checked_extract(&value)?,
                "weights" => {
                    options.weights = if value.is_none() {
                        None
                    } else {
                        Some(
                            value
                                .extract::<super::RealArrayDyn>()
                                .and_then(|value| super::scalar_or_vector(Some(value), "weights"))?
                                .unwrap(),
                        )
                    }
                }
                "score_good" => {
                    options.policy.good = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["geometric-mean", "worst-case"]
                    ) {
                        Some("geometric-mean") => designopt_core::GoodScorePolicy::GeometricMean,
                        Some("worst-case") => designopt_core::GoodScorePolicy::WorstCase,
                        _ => {
                            return Err(PyValueError::new_err(
                                "score_good must be geometric-mean or worst-case",
                            ));
                        }
                    }
                }
                "score_bad" => {
                    options.policy.bad = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["euclidean-norm", "worst-case"]
                    ) {
                        Some("euclidean-norm") => designopt_core::BadScorePolicy::EuclideanNorm,
                        Some("worst-case") => designopt_core::BadScorePolicy::WorstCase,
                        _ => {
                            return Err(PyValueError::new_err(
                                "score_bad must be euclidean-norm or worst-case",
                            ));
                        }
                    }
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown region scoring option: {name}"
                    )));
                }
            }
        }
    }
    if options.weights.as_ref().is_some_and(|weights| {
        weights.is_empty()
            || weights
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
    }) {
        return Err(PyValueError::new_err("weights must be positive and finite"));
    }
    Ok(options)
}

/// Parse the `options` mapping of `CandidateRegion.planar`.
fn planar_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<PlanarRegionOptions> {
    let mut options = PlanarRegionOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "tolerance" => options.tolerance = checked_extract(&value)?,
                "shape_definition" => {
                    options.shape_definition =
                        designopt_regions::ShapeDefinition::parse(&value.extract::<String>()?)
                            .map_err(region_error)?
                }
                "measure_samples" => options.measure_samples = checked_extract(&value)?,
                "measure_estimation_factor" => {
                    options.measure_estimation_factor = checked_extract(&value)?
                }
                "normalize_growth_direction" => {
                    options.normalize_growth_direction = checked_extract(&value)?
                }
                "check_redundant_trimming_growth" => {
                    options.check_redundant_trimming_growth = checked_extract(&value)?
                }
                "check_redundant_trimming_update" => {
                    options.check_redundant_trimming_update = checked_extract(&value)?
                }
                "check_duplicate_points_growth" => {
                    options.check_duplicate_points_growth = checked_extract(&value)?
                }
                "check_duplicate_points_update" => {
                    options.check_duplicate_points_update = checked_extract(&value)?
                }
                "check_redundancy_cadence" => {
                    options.check_redundancy_cadence = checked_extract(&value)?
                }
                "perform_detailed_redundancy_check" => {
                    options.perform_detailed_redundancy_check = checked_extract(&value)?
                }
                "redundancy_margin" => options.redundancy_margin = checked_extract(&value)?,
                "redundancy_rule" => {
                    options.redundancy_rule =
                        designopt_regions::PlanarRedundancyRule::parse(&value.extract::<String>()?)
                            .map_err(region_error)?
                }
                // Rows that the witness rule projects: "evidence" (default) or "anchors".
                "witness_source" => {
                    options.witness_source =
                        designopt_regions::PlanarWitnessSource::parse(&value.extract::<String>()?)
                            .map_err(region_error)?
                }
                "growth_direction_type" => {
                    options.growth_direction = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["plane-direction", "away-from-center"]
                    ) {
                        Some("plane-direction") => PlanarGrowthDirection::PlaneDirection,
                        Some("away-from-center") => PlanarGrowthDirection::AwayFromCenter,
                        _ => {
                            return Err(PyValueError::new_err(
                                "growth_direction_type must be plane-direction or away-from-center",
                            ));
                        }
                    }
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown planar option: {name}"
                    )));
                }
            }
        }
    }
    options.validate().map_err(region_error)?;
    Ok(options)
}

/// Accepted names of `growth_direction_type` for corner regions.
const GROWTH_DIRECTION_TYPE_NAMES: &[&str] =
    &["proportional", "isotropic", "corner-direction", "diagonal"];

/// Parse the `options` mapping of `CandidateRegion.corner_removal`.
fn corner_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<CornerRegionOptions> {
    let mut options = CornerRegionOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "measure_samples" => options.measure_samples = checked_extract(&value)?,
                "measure_estimation_factor" => {
                    options.measure_estimation_factor = checked_extract(&value)?
                }
                "detach_tolerance" => options.detach_tolerance = checked_extract(&value)?,
                "shape_definition" => {
                    options.shape_definition =
                        designopt_regions::ShapeDefinition::parse(&value.extract::<String>()?)
                            .map_err(region_error)?
                }
                "normalize_growth_direction" => {
                    options.normalize_growth_direction = checked_extract(&value)?
                }
                "check_redundant_trimming_growth" => {
                    options.check_redundant_trimming_growth = checked_extract(&value)?
                }
                "check_redundant_trimming_update" => {
                    options.check_redundant_trimming_update = checked_extract(&value)?
                }
                "check_duplicate_points_growth" => {
                    options.check_duplicate_points_growth = checked_extract(&value)?
                }
                "check_duplicate_points_update" => {
                    options.check_duplicate_points_update = checked_extract(&value)?
                }
                "check_redundancy_cadence" => {
                    options.check_redundancy_cadence = checked_extract(&value)?
                }
                "redundancy_maximum_cells" => {
                    options.redundancy_maximum_cells = checked_extract(&value)?
                }
                "redundancy_neighbor_count" => {
                    options.redundancy_neighbor_count = checked_extract(&value)?
                }
                "sampling_box_maximum_points" => {
                    options.sampling_box_maximum_points = checked_extract(&value)?
                }
                "perform_detailed_redundancy_check" => {
                    options.perform_detailed_redundancy_check = checked_extract(&value)?
                }
                "growth_direction_type" => {
                    options.growth_direction = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        GROWTH_DIRECTION_TYPE_NAMES
                    ) {
                        Some("proportional") => CornerGrowthDirection::Proportional,
                        Some("isotropic") => CornerGrowthDirection::Isotropic,
                        Some("corner-direction") => CornerGrowthDirection::CornerDirection,
                        Some("diagonal") => CornerGrowthDirection::Diagonal,
                        _ => {
                            return Err(PyValueError::new_err(
                                designopt_core::choice_names::unknown_choice(
                                    "growth_direction_type",
                                    &value.to_string(),
                                    GROWTH_DIRECTION_TYPE_NAMES,
                                ),
                            ));
                        }
                    }
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown corner option: {name}"
                    )));
                }
            }
        }
    }
    options.validate().map_err(region_error)?;
    Ok(options)
}

/// Parse the `options` mapping of `CandidateRegion.fit_hull` and `CandidateRegion.pending_hull`.
fn hull_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<HullRegionOptions> {
    let mut options = HullRegionOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "normalize_variables" => options.normalize_variables = checked_extract(&value)?,
                "normalize_growth_direction" => {
                    options.normalize_growth_direction = checked_extract(&value)?
                }
                "classification_tolerance" => {
                    options.classification_tolerance = checked_extract(&value)?
                }
                "fast_trial_membership" => options.fast_trial_membership = checked_extract(&value)?,
                "keep_defining_rows_only" => {
                    options.keep_defining_rows_only = checked_extract(&value)?
                }
                "compute_variant_score" => options.scoring.enabled = checked_extract(&value)?,
                "variant_score_policy" => {
                    options.scoring =
                        scoring_options(Some(value.cast::<PyDict>()?), options.scoring.enabled)?
                }
                // Relative widening of the proposal box toward the outside evidence, a real in [0,
                // 1].
                "sampling_box_slack" => options.sampling_box_slack = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown hull option: {name}"
                    )));
                }
            }
        }
    }
    options.validate().map_err(region_error)?;
    Ok(options)
}

/// Parse the `options` mapping of `CandidateRegion.box_region` and `CandidateRegion.fit_box`.
fn box_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<BoxRegionOptions> {
    let mut options = BoxRegionOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "keep_defining_rows_only" => {
                    options.keep_defining_rows_only = checked_extract(&value)?
                }
                "sampling_box_slack" => options.sampling_box_slack = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!("unknown box option: {name}")));
                }
            }
        }
    }
    Ok(options)
}

/// Parse planar cuts: (anchor, inward normal, normalization) triples of finite vectors.
fn planar_cuts(values: &Bound<'_, PyAny>) -> PyResult<Vec<PlanarCut>> {
    values
        .try_iter()?
        .map(|value| {
            let (anchor, normal, scale): (RealArray1, RealArray1, RealArray1) = value?.extract()?;
            PlanarCut::new(anchor.0, normal.0, scale.0).map_err(region_error)
        })
        .collect()
}

/// Parse corner cuts: (anchor, direction) pairs; a direction must be a Boolean array.
fn corner_cuts(values: &Bound<'_, PyAny>) -> PyResult<Vec<CornerCut>> {
    values
        .try_iter()?
        .map(|value| {
            let (anchor, direction): (RealArray1, BooleanArray1) = value?.extract()?;
            CornerCut::new(anchor.0, direction.0).map_err(region_error)
        })
        .collect()
}

/// An immutable candidate region: a design-space subset with a membership rule.
///
/// A region has a kind: "bounding-box", "convex-hull", "planar" (a box cut by half-spaces),
/// "corner-removal" (a box with open orthants removed), or "dynamic" (a Python provider). Build one
/// with `box_region`, `fit_box`, `fit_hull`, `pending_hull`, `planar`, or `corner_removal`. Every
/// operation returns a new region and leaves this one unchanged.
///
/// The membership labels are authoritative. A score only ranks points: it is not a physical
/// distance, and no score changes a label. A region carries four boxes with different meanings:
/// `bounds` is the declared domain, `sampling_box` is a proposal box, `membership_box` is a
/// certified containing box, and `plot_envelope` is a drawing extent. A dynamic region can accept
/// points outside its domain.
///
/// Shared mappings:
/// - `geometry_work` (also `geometry`; dict or None): the work caps of exact geometry, with the
///   fields of the native `GeometryWorkPolicy` (designopt-regions), which documents their meanings
///   and defaults: `precision_digits`, `maximum_combinations`, `planar_vertex_method`,
///   `maximum_facets`, `maximum_cells`, `maximum_linear_programs`,
///   `maximum_linear_program_iterations`, and `linear_program_tolerance` (in [1e-10, 1e-3]). None
///   as a cap value disables that cap. An unknown key raises `ValueError("unknown geometry option:
///   <name>")`.
/// - `scoring` (dict or None): the built-in score of cut and hull regions. Keys: `enabled` (bool),
///   `weights` (None, or a positive finite scalar or one weight per cut or facet), `score_good`
///   ("geometric-mean" or "worst-case"), and `score_bad` ("euclidean-norm" or "worst-case").
///
/// Errors: invalid input raises `ValueError`. Unavailable geometry (degenerate points, a work cap,
/// or unavailable arithmetic) raises `RuntimeError` with a `geometry_status` attribute, such as
/// "work-limit". A failed provider call raises `RuntimeError` with a `region_operation` attribute,
/// unless the original Python exception is raised.
#[pyclass(name = "CandidateRegion", frozen, unsendable, module = "designoptrs")]
#[derive(Clone)]
pub(super) struct PyCandidateRegion {
    pub(super) inner: Region,
}

#[pymethods]
impl PyCandidateRegion {
    /// True when a cut or hull region still needs evidence to define its first envelope.
    #[getter]
    fn needs_initial_evidence(&self) -> bool {
        self.inner.needs_initial_evidence()
    }

    /// Return the planar or corner region with new cuts and new evidence.
    ///
    /// `samples` (2D array of float) is classified once, row by row. `cuts` has the form of the
    /// constructor (`planar` or `corner_removal`). `candidate` (`DesignBox` or None) sets the
    /// envelope; None infers it from the retained in-domain rows. Raises `ValueError` for another
    /// region kind.
    #[pyo3(signature=(samples,cuts,*,candidate=None))]
    fn generated(
        &self,
        samples: RealArray2,
        cuts: &Bound<'_, PyAny>,
        candidate: Option<&PyDesignBox>,
    ) -> PyResult<Self> {
        let envelope = candidate.map(|value| value.inner.clone());
        let inner = match &self.inner {
            Region::Planar(region) => Region::Planar(
                region
                    .generated(samples.as_array(), planar_cuts(cuts)?, envelope)
                    .map_err(region_error)?,
            ),
            Region::CornerRemoval(region) => Region::CornerRemoval(
                region
                    .generated(samples.as_array(), corner_cuts(cuts)?, envelope)
                    .map_err(region_error)?,
            ),
            _ => {
                return Err(PyValueError::new_err(
                    "generated requires planar or corner geometry",
                ));
            }
        };
        Ok(Self { inner })
    }

    /// Return the planar or corner region with added cuts and evidence refreshed once.
    ///
    /// The stored pruning options apply. `trial=True` skips the detailed redundancy proofs. The
    /// membership envelope stays fixed after initialization. `geometry_work` is checked but not
    /// used. Raises `ValueError` for another region kind.
    #[pyo3(signature=(samples,cuts,*,trial=false,geometry_work=None))]
    fn updated(
        &self,
        samples: RealArray2,
        cuts: &Bound<'_, PyAny>,
        #[pyo3(from_py_with=checked_extract)] trial: bool,
        geometry_work: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        geometry_options(geometry_work)?;
        let inner = match &self.inner {
            Region::Planar(region) => Region::Planar(
                region
                    .updated(samples.as_array(), &planar_cuts(cuts)?, trial)
                    .map_err(region_error)?,
            ),
            Region::CornerRemoval(region) => Region::CornerRemoval(
                region
                    .updated(samples.as_array(), &corner_cuts(cuts)?, trial)
                    .map_err(region_error)?,
            ),
            _ => {
                return Err(PyValueError::new_err(
                    "updated requires planar or corner geometry",
                ));
            }
        };
        Ok(Self { inner })
    }
    /// Return an uninitialized hull region, or a hull seeded from the `candidate` box.
    ///
    /// `options`: as for `fit_hull`.
    #[staticmethod]
    #[pyo3(signature=(domain,*,candidate=None,options=None))]
    fn pending_hull(
        domain: &PyDesignBox,
        candidate: Option<&PyDesignBox>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let region = match candidate {
            Some(value) => ConvexHullRegion::from_box(
                domain.inner.clone(),
                value.inner.clone(),
                &GeometryWorkPolicy::default(),
            ),
            None => ConvexHullRegion::new(domain.inner.clone()),
        }
        .map_err(region_error)?
        .with_options(hull_options(options)?)
        .map_err(region_error)?;
        Ok(Self {
            inner: Region::ConvexHull(region),
        })
    }
    /// Return the region with finite evidence rows attached by its initialization or fixed-envelope
    /// rule.
    fn with_evidence(&self, samples: RealArray2) -> PyResult<Self> {
        Ok(Self {
            inner: finish(self.inner.with_evidence(samples.as_array()), &[&self.inner])?,
        })
    }
    /// Return the facet deficits of a hull region before aggregate ranking.
    ///
    /// The result has one row per sample and one column per facet; a positive deficit rejects the
    /// point. `tolerance` (float or None) replaces the automatic allowance; None uses the stored
    /// tolerance, then the automatic allowance. Raises `ValueError` for another region kind or
    /// invalid rows, and `RuntimeError` with `geometry_status` for a pending box seed (it has no
    /// facets) or a deficit that is not finite.
    #[pyo3(signature=(samples,*,tolerance=None))]
    fn facet_deficits<'py>(
        &self,
        py: Python<'py>,
        samples: RealArray2,
        #[pyo3(from_py_with=checked_extract)] tolerance: Option<f64>,
    ) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        match &self.inner {
            Region::ConvexHull(region) => Ok(region
                .facet_deficits(samples.as_array(), tolerance)
                .map_err(region_error)?
                .into_pyarray(py)),
            _ => Err(PyValueError::new_err(
                "facet_deficits requires hull geometry",
            )),
        }
    }
    /// Compare this region with `other` on the same domain.
    ///
    /// The rule depends on the kinds: exact box comparison, convex Hausdorff distance, or canonical
    /// corner faces. Returns the comparison record with the actual geometry work. A work cap gives
    /// an incomplete record, never a false zero change.
    #[pyo3(signature = (other, *, geometry_work=None))]
    fn geometry_change(
        &self,
        py: Python<'_>,
        other: &Self,
        geometry_work: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let result = finish(
            geometry_change_evidence(&self.inner, &other.inner, &geometry_options(geometry_work)?),
            &[&self.inner, &other.inner],
        )?;
        to_python(py, &result)
    }

    /// Return whether this region lies completely inside `container`.
    ///
    /// Convex comparisons on matching domains use the solver tolerance of `geometry_work`. A
    /// comparison between corner and convex geometry raises `ValueError`. A work cap raises
    /// `RuntimeError` with `geometry_status`.
    #[pyo3(signature = (container, *, geometry_work=None))]
    fn is_subset(
        &self,
        container: &Self,
        geometry_work: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<bool> {
        finish(
            geometry_is_subset(
                &self.inner,
                &container.inner,
                &geometry_options(geometry_work)?,
            ),
            &[&self.inner, &container.inner],
        )
    }
    /// Fit the tight inclusive box of the finite rows labeled inside, and keep the aligned labels.
    ///
    /// `options` (dict or None): `keep_defining_rows_only` (default False) keeps only the rows that
    /// define the box after each full update; `sampling_box_slack` (a real in [0, 1], default 0)
    /// widens the proposal box toward the outside evidence. Both act at later full updates and do
    /// not change membership.
    #[staticmethod]
    #[pyo3(signature = (domain, samples, inside, *, options=None))]
    fn fit_box(
        domain: &PyDesignBox,
        samples: RealArray2,
        inside: BooleanArray1,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let options = box_options(options)?;
        Ok(Self {
            inner: Region::BoundingBox(
                BoundingBoxRegion::fit(domain.inner.clone(), samples.as_array(), inside.0.view())
                    .map_err(region_error)?
                    .with_options(options)
                    .map_err(region_error)?,
            ),
        })
    }
    /// Return a box region: the whole domain, or the contained `candidate` box.
    ///
    /// Fixed candidate coordinates are valid. `options`: as for `fit_box`.
    #[staticmethod]
    #[pyo3(signature = (domain, candidate=None, *, options=None))]
    fn box_region(
        domain: &PyDesignBox,
        candidate: Option<&PyDesignBox>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let options = box_options(options)?;
        let region = if let Some(candidate) = candidate {
            BoundingBoxRegion::from_box(domain.inner.clone(), candidate.inner.clone())
        } else {
            BoundingBoxRegion::new(domain.inner.clone())
        }
        .map_err(region_error)?
        .with_options(options)
        .map_err(region_error)?;
        Ok(Self {
            inner: Region::BoundingBox(region),
        })
    }

    /// Fit a full-dimensional convex hull to the finite rows labeled inside.
    ///
    /// `options` (dict or None): the fields of the native `HullRegionOptions` (designopt-regions),
    /// which documents their meanings and defaults: `normalize_variables`,
    /// `normalize_growth_direction`, `classification_tolerance`, `fast_trial_membership`,
    /// `keep_defining_rows_only`, `sampling_box_slack`, `compute_variant_score` (the scoring
    /// switch), and `variant_score_policy` (a scoring mapping, see `CandidateRegion`). Degenerate
    /// evidence or an exceeded geometry cap raises `RuntimeError` with `geometry_status`.
    #[staticmethod]
    #[pyo3(signature = (domain, samples, inside, *, geometry_work=None, options=None))]
    fn fit_hull(
        domain: &PyDesignBox,
        samples: RealArray2,
        inside: BooleanArray1,
        geometry_work: Option<&Bound<'_, PyDict>>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Region::ConvexHull(
                ConvexHullRegion::fit_with_options(
                    domain.inner.clone(),
                    samples.as_array(),
                    inside.0.view(),
                    &geometry_options(geometry_work)?,
                    hull_options(options)?,
                )
                .map_err(region_error)?,
            ),
        })
    }

    /// Return a box intersected with inclusive half-spaces.
    ///
    /// `cuts`: a sequence of (anchor, inward_normal, normalization) triples of finite vectors.
    /// `candidate` (`DesignBox` or None) sets the envelope. `variant_score` (bool) is the initial
    /// scoring switch. `options` (dict or None): the fields of the native `PlanarRegionOptions`
    /// (designopt-regions), which documents their meanings and defaults: `tolerance`,
    /// `shape_definition`, `measure_samples`, `measure_estimation_factor`,
    /// `normalize_growth_direction`, `check_redundant_trimming_growth`,
    /// `check_redundant_trimming_update`, `check_duplicate_points_growth`,
    /// `check_duplicate_points_update`, `check_redundancy_cadence`,
    /// `perform_detailed_redundancy_check`, `redundancy_margin`, `redundancy_rule`,
    /// `witness_source` ("evidence" or "anchors"), and `growth_direction_type` ("plane-direction"
    /// or "away-from-center"). `scoring`: see `CandidateRegion`.
    #[staticmethod]
    #[pyo3(signature = (domain, cuts, *, candidate=None, variant_score=false, options=None, scoring=None))]
    fn planar(
        domain: &PyDesignBox,
        cuts: &Bound<'_, PyAny>,
        candidate: Option<&PyDesignBox>,
        #[pyo3(from_py_with = checked_extract)] variant_score: bool,
        options: Option<&Bound<'_, PyDict>>,
        scoring: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let parsed = planar_cuts(cuts)?;
        let region = match candidate {
            Some(value) => {
                PlanarRegion::from_box(domain.inner.clone(), value.inner.clone(), parsed)
            }
            None => PlanarRegion::new(domain.inner.clone(), parsed),
        }
        .map_err(region_error)?
        .with_options(planar_options(options)?)
        .map_err(region_error)?
        .with_scoring(scoring_options(scoring, variant_score)?);
        Ok(Self {
            inner: Region::Planar(region),
        })
    }

    /// Return a box with open orthants removed.
    ///
    /// `cuts`: a sequence of (finite_anchor, direction) pairs; `direction` is a Boolean array,
    /// where True removes the side above the anchor. Points equal to the anchor stay inside. A
    /// numeric direction array raises `TypeError`. `options` (dict or None): the fields of the
    /// native `CornerRegionOptions` (designopt-regions), which documents their meanings and
    /// defaults: `measure_samples`, `measure_estimation_factor`, `detach_tolerance`,
    /// `shape_definition`, `normalize_growth_direction`, `check_redundant_trimming_growth`,
    /// `check_redundant_trimming_update`, `check_duplicate_points_growth`,
    /// `check_duplicate_points_update`, `check_redundancy_cadence`, `redundancy_maximum_cells`,
    /// `redundancy_neighbor_count`, `sampling_box_maximum_points`,
    /// `perform_detailed_redundancy_check`, and `growth_direction_type` ("proportional",
    /// "isotropic", "corner-direction", or "diagonal"). The other parameters are as for `planar`.
    #[staticmethod]
    #[pyo3(signature = (domain, cuts, *, candidate=None, variant_score=false, options=None, scoring=None))]
    fn corner_removal(
        domain: &PyDesignBox,
        cuts: &Bound<'_, PyAny>,
        candidate: Option<&PyDesignBox>,
        #[pyo3(from_py_with = checked_extract)] variant_score: bool,
        options: Option<&Bound<'_, PyDict>>,
        scoring: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let parsed = corner_cuts(cuts)?;
        let region = match candidate {
            Some(value) => {
                CornerRemovalRegion::from_box(domain.inner.clone(), value.inner.clone(), parsed)
            }
            None => CornerRemovalRegion::new(domain.inner.clone(), parsed),
        }
        .map_err(region_error)?
        .with_options(corner_options(options)?)
        .map_err(region_error)?
        .with_scoring(scoring_options(scoring, variant_score)?);
        Ok(Self {
            inner: Region::CornerRemoval(region),
        })
    }

    /// The region kind: "bounding-box", "convex-hull", "planar", "corner-removal", or "dynamic".
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            Region::BoundingBox(_) => "bounding-box",
            Region::ConvexHull(_) => "convex-hull",
            Region::Planar(_) => "planar",
            Region::CornerRemoval(_) => "corner-removal",
            Region::Dynamic(_) => "dynamic",
        }
    }

    /// The declared finite domain, as a new `DesignBox`. It is not a containment certificate; see
    /// `membership_box`.
    #[getter]
    fn bounds(&self) -> PyDesignBox {
        PyDesignBox {
            inner: self.inner.bounds().clone(),
        }
    }

    /// The proposal box, as a new `DesignBox`. Proposed points still need a membership check, and
    /// accepted points can lie outside it.
    #[getter]
    fn sampling_box(&self) -> PyDesignBox {
        PyDesignBox {
            inner: self.inner.sampling_box().clone(),
        }
    }

    /// A certified box that contains every member, or None when the region declares none.
    #[getter]
    fn membership_box(&self) -> Option<PyDesignBox> {
        self.inner.membership_box().map(|inner| PyDesignBox {
            inner: inner.clone(),
        })
    }

    /// The plotting extent, as a new `DesignBox`. It is not a membership bound.
    #[getter]
    fn plot_envelope(&self) -> PyDesignBox {
        PyDesignBox {
            inner: self.inner.plot_envelope().clone(),
        }
    }

    /// The retained evidence (sample, inside, and shape arrays), or None when the region keeps
    /// none.
    #[getter]
    fn definition(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .definition()
            .map(|value| to_python(py, value))
            .transpose()
    }

    /// Classify finite rows (one design per row) and return the record `{is_inside, score}`.
    ///
    /// `include_bounding_box=False` drops the envelope box from the test, and
    /// `distance_to_plane_tolerance` (float or None) replaces the stored plane tolerance. Both need
    /// cut geometry; the tolerance needs a planar region. Otherwise they raise `ValueError`.
    #[pyo3(signature=(samples,*,include_bounding_box=true,distance_to_plane_tolerance=None))]
    fn classify(
        &self,
        py: Python<'_>,
        samples: RealArray2,
        #[pyo3(from_py_with=checked_extract)] include_bounding_box: bool,
        #[pyo3(from_py_with=checked_extract)] distance_to_plane_tolerance: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let result = match &self.inner {
            Region::Planar(region) => region.classify_with_options(
                samples.as_array(),
                include_bounding_box,
                distance_to_plane_tolerance,
            ),
            Region::CornerRemoval(region) if distance_to_plane_tolerance.is_none() => {
                region.classify_with_options(samples.as_array(), include_bounding_box)
            }
            _ if !include_bounding_box || distance_to_plane_tolerance.is_some() => {
                return Err(PyValueError::new_err(
                    "query envelope and plane-tolerance controls require cut geometry",
                ));
            }
            _ => self.inner.classify(samples.as_array()),
        };
        let result = finish(result, &[&self.inner])?;
        to_python(py, &result)
    }

    /// Return one inclusive membership label per finite row.
    ///
    /// The labels equal the `is_inside` labels of `classify`, but no score is computed, so errors
    /// that only the score arithmetic raises do not occur.
    fn contains<'py>(
        &self,
        py: Python<'py>,
        samples: RealArray2,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        Ok(finish(self.inner.inside_labels(samples.as_array()), &[&self.inner])?.into_pyarray(py))
    }

    /// Return the region grown by `rate`, a finite nonnegative fraction of the domain widths.
    ///
    /// A required refit that exceeds `geometry_work` raises `RuntimeError` with `geometry_status`.
    #[pyo3(signature = (rate, *, geometry_work=None))]
    fn expanded(
        &self,
        #[pyo3(from_py_with = checked_extract)] rate: f64,
        geometry_work: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: finish(
                self.inner.expanded(rate, &geometry_options(geometry_work)?),
                &[&self.inner],
            )?,
        })
    }

    /// Return the exact measure in design-space units, or None when only an estimate is available.
    #[pyo3(signature = (*, geometry_work=None))]
    fn exact_measure(&self, geometry_work: Option<&Bound<'_, PyDict>>) -> PyResult<Option<f64>> {
        finish(
            self.inner.exact_measure(&geometry_options(geometry_work)?),
            &[&self.inner],
        )
    }

    /// Return the vertices, facets, and measure of a planar region or of one slice.
    ///
    /// Parameters:
    /// - `tolerance` (float): the plane tolerance in unit-envelope coordinates, finite and at least
    ///   0. Default 1e-9.
    /// - `fixed_variables` (array of float or None): one value per coordinate, NaN for a free
    ///   coordinate. A fixed value must lie inside the domain.
    /// - `maximum_candidates` (int or None): positive cap on the plane choices examined; None sets
    ///   no cap. Default 1000000.
    ///
    /// Returns: the `PlanarHullEvidence` record. A work cap or unavailable arithmetic gives no
    /// arrays, no measure, and an explicit `status`. An empty slice is complete with measure 0.
    ///
    /// Raises:
    /// - `ValueError`: invalid inputs, or a region that is not planar.
    #[pyo3(
        signature = (tolerance=1e-9, fixed_variables=None, *, maximum_candidates=Some(1_000_000)),
        text_signature = "($self, tolerance=1e-9, fixed_variables=None, *, maximum_candidates=1000000)"
    )]
    fn convex_hull_evidence(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = checked_extract)] tolerance: f64,
        fixed_variables: Option<RealArray1>,
        #[pyo3(from_py_with = checked_extract)] maximum_candidates: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let Region::Planar(region) = &self.inner else {
            return Err(PyValueError::new_err(
                "convex_hull_evidence requires planar geometry",
            ));
        };
        let options = PlanarHullOptions {
            tolerance,
            fixed_variables: fixed_variables.map(|values| values.0),
            maximum_candidates,
        };
        to_python(
            py,
            &region
                .convex_hull_evidence(&options)
                .map_err(region_error)?,
        )
    }
}

/// Return the normalized description of a region that the geometry comparisons use.
///
/// Parameters:
/// - `region` (`CandidateRegion`): a native region.
/// - `geometry` (dict or None): the geometry work mapping (see `CandidateRegion`);
///   `precision_digits` sets the rounding.
///
/// Returns: the `GeometryDescription` record `{kind, bounds, boundary, complete, status}`, in
/// coordinates normalized to the declared domain. A work or arithmetic limit gives
/// `complete=False`, no arrays, and the status; it is not an error.
///
/// Raises:
/// - `ValueError`: an invalid policy, or a dynamic region, which has no native description.
#[pyfunction(name = "describe_geometry", signature = (region, *, geometry=None))]
fn py_describe_geometry(
    py: Python<'_>,
    region: &PyCandidateRegion,
    geometry: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let description = finish(
        describe_geometry(&region.inner, &geometry_options(geometry)?),
        &[&region.inner],
    )?;
    to_python(py, &description)
}

/// Draw `count` rows inside a region.
///
/// Parameters:
/// - `region` (`CandidateRegion`): the region.
/// - `count` (int): the number of rows to draw.
/// - `method` (str): "rejection" (default) draws uniform proposals in the sampling box and keeps
///   the members; the rows cover the whole region only when the sampling box contains it. "native"
///   uses a direct provider of the region when it declares one, else rejection; a provider defines
///   its own distribution. "hit-and-run" runs an exact-chord hit-and-run chain; a finite chain can
///   stay correlated.
/// - `options` (dict or None): for "rejection" and "native", the fields of the native
///   `RegionSamplingOptions` (designopt-regions): `maximum_evaluations`, `maximum_batches`,
///   `maximum_refill_batch_size`, `adaptive_batch_size`, `maximum_padding`, and `retain_history`.
///   For "hit-and-run", the fields of the native `HitAndRunOptions`: `burn_in`, `thinning`,
///   `maximum_direction_attempts`, `maximum_seed_proposals`, `initial_point`, `maximum_proposals`,
///   `maximum_transitions`, and `retain_history`. The native types document the meanings and
///   defaults.
/// - `seed` (int): the seed of an independent random stream. Default 0.
///
/// Returns: the sampling record: the samples (possibly fewer than `count`), the actual work counts,
/// the termination, the elapsed time, and the optional history.
///
/// Raises:
/// - `ValueError`: an unknown method or option key, or invalid input.
#[pyfunction(name = "sample_region", signature = (region, count, *, method="rejection", options=None, seed=0))]
fn py_sample_region(
    py: Python<'_>,
    region: &PyCandidateRegion,
    #[pyo3(from_py_with = checked_extract)] count: usize,
    method: &str,
    options: Option<&Bound<'_, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
) -> PyResult<Py<PyAny>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = match designopt_core::choice!(method, ["native", "rejection", "hit-and-run"]) {
        Some("native") => designopt_regions::sample_region(
            &region.inner,
            count,
            &mut rng,
            &sampling_options(options)?,
        ),
        Some("rejection") => {
            sample_rejection(&region.inner, count, &mut rng, &sampling_options(options)?)
        }
        Some("hit-and-run") => {
            let mut controls = HitAndRunOptions::default();
            if let Some(options) = options {
                for (key, value) in options {
                    match key.extract::<String>()?.as_str() {
                        "burn_in" => controls.burn_in = checked_extract(&value)?,
                        "thinning" => controls.thinning = checked_extract(&value)?,
                        "maximum_direction_attempts" => {
                            controls.maximum_direction_attempts = checked_extract(&value)?
                        }
                        "maximum_seed_proposals" => {
                            controls.maximum_seed_proposals = checked_extract(&value)?
                        }
                        "initial_point" => {
                            controls.initial_point = if value.is_none() {
                                None
                            } else {
                                Some(value.extract::<RealArray1>()?.0)
                            }
                        }
                        "maximum_proposals" => {
                            controls.maximum_proposals = checked_extract(&value)?
                        }
                        "maximum_transitions" => {
                            controls.maximum_transitions = checked_extract(&value)?
                        }
                        "retain_history" => controls.retain_history = checked_extract(&value)?,
                        name => {
                            return Err(PyValueError::new_err(format!(
                                "unknown hit-and-run option: {name}"
                            )));
                        }
                    }
                }
            }
            sample_hit_and_run(&region.inner, count, &mut rng, &controls)
        }
        _ => {
            return Err(PyValueError::new_err(
                "method must be native, rejection, or hit-and-run",
            ));
        }
    };
    let result = finish(result, &[&region.inner])?;
    to_python(py, &result)
}

/// Return the exact or Monte Carlo measure of a region, in design-space units.
///
/// Parameters:
/// - `region` (`CandidateRegion`): the region.
/// - `options` (dict or None): the fields of the native `MeasureOptions` (designopt-regions), which
///   documents their meanings and defaults: `number_samples` (None uses the default count of the
///   region), `seed`, `confidence_level`, `refresh`, `prefer_exact`, `maximum_membership_rows`
///   (None sets no cap), and `evaluation_batch_size` (a positive row count, or None for one batch).
/// - `geometry_work` (dict or None): see `CandidateRegion`.
///
/// Returns: the measure record with the actual sample counts and the standard error. `inside_count`
/// is None for an exact measure. A zero Monte Carlo estimate does not prove that the region is
/// empty.
#[pyfunction(name = "estimate_region_measure", signature = (region, *, options=None, geometry_work=None))]
fn py_estimate_measure(
    py: Python<'_>,
    region: &PyCandidateRegion,
    options: Option<&Bound<'_, PyDict>>,
    geometry_work: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let result = finish(
        estimate_measure(
            &region.inner,
            &measure_options(options)?,
            &geometry_options(geometry_work)?,
        ),
        &[&region.inner],
    )?;
    to_python(py, &result)
}

/// Register `CandidateRegion` and the region sampling, measure, trimming, and description
/// functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCandidateRegion>()?;
    module.add_function(wrap_pyfunction!(py_sample_region, module)?)?;
    module.add_function(wrap_pyfunction!(py_estimate_measure, module)?)?;
    module.add_function(wrap_pyfunction!(region_trimming_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(py_describe_geometry, module)?)?;
    Ok(())
}

/// Propose planar or corner cuts that remove a target row from finite evidence.
///
/// Parameters:
/// - `samples` (2D array of float): finite rows, one design per row.
/// - `target` (int): the zero-based row to remove.
/// - `keep` (1D array of bool): one preferred keep label per row.
/// - `kind` (str): "planar" (default) or "corner-removal".
/// - `options` (dict or None): the fields of the native `PlanarTrimmingOptions` or
///   `CornerTrimmingOptions` (designopt-regions); omitted keys keep their defaults.
/// - `geometry_work` (dict or None): checked but not used.
///
/// Returns: the list of proposals. Each proposal holds its cut and its actual removal mask. A
/// preferred keep row can still be removed, and the target can remain.
///
/// Raises:
/// - `ValueError`: an unknown kind or invalid input.
/// - `RuntimeError` with `geometry_status`: more candidates than `maximum_candidates`, or
///   arithmetic that cannot be represented.
#[pyfunction(signature = (samples, target, keep, *, kind="planar", options=None, geometry_work=None))]
fn region_trimming_candidates(
    py: Python<'_>,
    samples: RealArray2,
    #[pyo3(from_py_with = checked_extract)] target: usize,
    keep: BooleanArray1,
    kind: &str,
    options: Option<&Bound<'_, PyDict>>,
    geometry_work: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    geometry_options(geometry_work)?;
    let proposals = match designopt_core::choice!(kind, ["planar", "corner-removal"]) {
        Some("planar") => planar_trimming_candidates(
            samples.as_array(),
            target,
            keep.0.view(),
            &super::components::planar_options(options)?,
        ),
        Some("corner-removal") => corner_removal_candidates(
            samples.as_array(),
            target,
            keep.0.view(),
            &super::components::corner_options(options)?,
        ),
        _ => {
            return Err(PyValueError::new_err(
                "kind must be planar or corner-removal",
            ));
        }
    }
    .map_err(region_error)?;
    to_python(py, &proposals)
}

/// Convert a native record into copied Python values; nonfinite numbers stay unchanged and absent
/// values become None.
pub(super) fn to_python<T: serde::Serialize + ?Sized>(
    py: Python<'_>,
    value: &T,
) -> PyResult<Py<PyAny>> {
    value
        .serialize(evidence::Serializer { py, skip: &[] })
        .map_err(|error| error.0)
}

/// Convert one native record like `to_python`, but write None for the named top-level fields.
///
/// The caller replaces each named field with a typed conversion afterwards. The placeholder keeps
/// the key order of `to_python`, because a Python dictionary keeps the position of a key when its
/// value is replaced. This avoids a conversion whose result the caller discards. Nested records
/// convert completely.
pub(super) fn to_python_except<T: serde::Serialize + ?Sized>(
    py: Python<'_>,
    value: &T,
    replaced: &'static [&'static str],
) -> PyResult<Py<PyAny>> {
    value
        .serialize(evidence::Serializer { py, skip: replaced })
        .map_err(|error| error.0)
}

/// Convert native records directly to Python objects, so nonfinite numbers do not pass through
/// JSON.
mod evidence {
    use super::*;
    use numpy::PyArrayMethods;
    use pyo3::IntoPyObjectExt;
    use serde::ser::{
        self, Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
        SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
    };
    use std::fmt;

    #[derive(Debug)]
    pub(super) struct Error(pub(super) PyErr);
    impl fmt::Display for Error {
        /// Describe a Python allocation or serialization failure without replacing its exception.
        fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
            self.0.fmt(output)
        }
    }
    impl std::error::Error for Error {}
    impl ser::Error for Error {
        /// Report unsupported native serialization as a Python RuntimeError.
        fn custom<T: fmt::Display>(message: T) -> Self {
            Self(PyRuntimeError::new_err(message.to_string()))
        }
    }
    impl From<PyErr> for Error {
        /// Preserve the Python exception produced by a direct container operation.
        fn from(error: PyErr) -> Self {
            Self(error)
        }
    }

    /// Convert one native value into Python objects.
    ///
    /// `skip` names the fields of the top-level record that become None placeholders.
    /// Nested values always use an empty list, so they serialize completely.
    pub(super) struct Serializer<'py> {
        pub(super) py: Python<'py>,
        pub(super) skip: &'static [&'static str],
    }
    pub(super) struct Sequence<'py> {
        py: Python<'py>,
        values: Bound<'py, PyList>,
        tag: Option<String>,
    }
    pub(super) struct Mapping<'py> {
        py: Python<'py>,
        values: Bound<'py, PyDict>,
        key: Option<Py<PyAny>>,
        name: &'static str,
        dtype: Option<&'static str>,
        /// Flat float64 or Boolean ndarray elements, collected without one Python object per element.
        typed: Option<TypedData>,
        skip: &'static [&'static str],
        tag: Option<String>,
    }

    /// The flat elements of one ndarray record in a typed Rust buffer.
    ///
    /// ndarray serializes an array as a record named `Array` with the fields `v`, `dim`, and `data`.
    /// `data` lists the elements in logical (row-major) order. For float64 and Boolean
    /// elements, the serializer copies them here and builds the NumPy array with one
    /// buffer copy. Other element types keep the general list conversion.
    enum TypedData {
        Float(Vec<f64>),
        Boolean(Vec<bool>),
    }

    impl TypedData {
        /// Collect the `data` sequence when the detected dtype has a typed buffer; otherwise return None.
        fn collect<T: Serialize + ?Sized>(dtype: &str, value: &T) -> Result<Option<Self>, Error> {
            let mut data = match dtype {
                "float64" => Self::Float(Vec::new()),
                "bool" => Self::Boolean(Vec::new()),
                _ => return Ok(None),
            };
            value.serialize(Elements(&mut data))?;
            Ok(Some(data))
        }

        /// Copy the elements into a new NumPy-owned C-order array with the recorded shape.
        ///
        /// NumPy allocates and owns the array, as `numpy.array(..., copy=True).copy()` does.
        /// The dtype is NumPy float64 or bool, and an empty shape gives a zero-dimensional array.
        fn into_numpy(self, py: Python<'_>, shape: &[usize]) -> Result<Py<PyAny>, Error> {
            match self {
                Self::Float(values) => filled_array(py, shape, &values),
                Self::Boolean(values) => filled_array(py, shape, &values),
            }
        }
    }

    /// Allocate a zero-filled NumPy array of the given shape and copy the flat row-major values into it.
    fn filled_array<T: numpy::Element + Copy>(
        py: Python<'_>,
        shape: &[usize],
        values: &[T],
    ) -> Result<Py<PyAny>, Error> {
        if shape.iter().product::<usize>() != values.len() {
            return Err(Error(PyValueError::new_err(
                "ndarray data does not match its recorded shape",
            )));
        }
        let array = numpy::PyArrayDyn::<T>::zeros(py, shape.to_vec(), false);
        array
            .readwrite()
            .as_slice_mut()
            .map_err(|error| Error(PyRuntimeError::new_err(error.to_string())))?
            .copy_from_slice(values);
        Ok(array.into_any().unbind())
    }

    /// Report a `data` element whose type differs from the dtype detected from the native type name.
    fn element_mismatch() -> Error {
        Error(PyRuntimeError::new_err(
            "ndarray data element does not match its detected dtype",
        ))
    }

    /// A serde serializer that appends the scalar elements of one ndarray `data` sequence to a typed buffer.
    struct Elements<'a>(&'a mut TypedData);

    macro_rules! reject_scalars {
        ($($method:ident : $kind:ty),+ $(,)?) => {$ (
            #[doc = "Reject a scalar that is not an element of the detected ndarray dtype."]
            fn $method(self, _value: $kind) -> Result<(), Error> { Err(element_mismatch()) }
        )+};
    }
    impl ser::Serializer for Elements<'_> {
        type Ok = ();
        type Error = Error;
        type SerializeSeq = Self;
        type SerializeTuple = ser::Impossible<(), Error>;
        type SerializeTupleStruct = ser::Impossible<(), Error>;
        type SerializeTupleVariant = ser::Impossible<(), Error>;
        type SerializeMap = ser::Impossible<(), Error>;
        type SerializeStruct = ser::Impossible<(), Error>;
        type SerializeStructVariant = ser::Impossible<(), Error>;
        reject_scalars!(serialize_i8: i8, serialize_i16: i16, serialize_i32: i32,
            serialize_i64: i64, serialize_u8: u8, serialize_u16: u16, serialize_u32: u32,
            serialize_u64: u64, serialize_f32: f32, serialize_char: char,
            serialize_str: &str, serialize_bytes: &[u8]);
        /// Append one float64 element.
        fn serialize_f64(self, value: f64) -> Result<(), Error> {
            match self.0 {
                TypedData::Float(values) => {
                    values.push(value);
                    Ok(())
                }
                TypedData::Boolean(_) => Err(element_mismatch()),
            }
        }
        /// Append one Boolean element.
        fn serialize_bool(self, value: bool) -> Result<(), Error> {
            match self.0 {
                TypedData::Boolean(values) => {
                    values.push(value);
                    Ok(())
                }
                TypedData::Float(_) => Err(element_mismatch()),
            }
        }
        /// Reserve the announced element count and collect the following elements.
        fn serialize_seq(self, len: Option<usize>) -> Result<Self, Error> {
            match &mut *self.0 {
                TypedData::Float(values) => values.reserve(len.unwrap_or(0)),
                TypedData::Boolean(values) => values.reserve(len.unwrap_or(0)),
            }
            Ok(self)
        }
        /// Reject an absent element; ndarray elements of this dtype are never optional.
        fn serialize_none(self) -> Result<(), Error> {
            Err(element_mismatch())
        }
        /// Reject an optional element.
        fn serialize_some<T: Serialize + ?Sized>(self, _value: &T) -> Result<(), Error> {
            Err(element_mismatch())
        }
        /// Reject a unit element.
        fn serialize_unit(self) -> Result<(), Error> {
            Err(element_mismatch())
        }
        /// Reject a unit-struct element.
        fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Error> {
            Err(element_mismatch())
        }
        /// Reject an enum element.
        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
        ) -> Result<(), Error> {
            Err(element_mismatch())
        }
        /// Reject a wrapped element.
        fn serialize_newtype_struct<T: Serialize + ?Sized>(
            self,
            _name: &'static str,
            _value: &T,
        ) -> Result<(), Error> {
            Err(element_mismatch())
        }
        /// Reject a tagged element.
        fn serialize_newtype_variant<T: Serialize + ?Sized>(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _value: &T,
        ) -> Result<(), Error> {
            Err(element_mismatch())
        }
        /// Reject a tuple element.
        fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Error> {
            Err(element_mismatch())
        }
        /// Reject a tuple-struct element.
        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleStruct, Error> {
            Err(element_mismatch())
        }
        /// Reject a tuple-variant element.
        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleVariant, Error> {
            Err(element_mismatch())
        }
        /// Reject a mapping element.
        fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Error> {
            Err(element_mismatch())
        }
        /// Reject a record element.
        fn serialize_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStruct, Error> {
            Err(element_mismatch())
        }
        /// Reject a struct-variant element.
        fn serialize_struct_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStructVariant, Error> {
            Err(element_mismatch())
        }
    }
    impl SerializeSeq for Elements<'_> {
        type Ok = ();
        type Error = Error;
        /// Append the next scalar element in logical order.
        fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
            value.serialize(Elements(&mut *self.0))
        }
        /// Finish the typed buffer.
        fn end(self) -> Result<(), Error> {
            Ok(())
        }
    }

    macro_rules! primitive {
        ($($method:ident : $kind:ty),+ $(,)?) => {$ (
            #[doc = "Copy one native scalar directly into Python without numeric JSON conversion."]
            fn $method(self, value: $kind) -> Result<Self::Ok, Self::Error> { Ok(value.into_py_any(self.py)?) }
        )+};
    }
    impl<'py> ser::Serializer for Serializer<'py> {
        type Ok = Py<PyAny>;
        type Error = Error;
        type SerializeSeq = Sequence<'py>;
        type SerializeTuple = Sequence<'py>;
        type SerializeTupleStruct = Sequence<'py>;
        type SerializeTupleVariant = Sequence<'py>;
        type SerializeMap = Mapping<'py>;
        type SerializeStruct = Mapping<'py>;
        type SerializeStructVariant = Mapping<'py>;
        primitive!(serialize_bool: bool, serialize_i8: i8, serialize_i16: i16, serialize_i32: i32,
            serialize_i64: i64, serialize_i128: i128, serialize_u8: u8, serialize_u16: u16,
            serialize_u32: u32, serialize_u64: u64, serialize_u128: u128, serialize_f32: f32,
            serialize_f64: f64, serialize_char: char, serialize_str: &str, serialize_bytes: &[u8]);
        /// Preserve absent optional evidence as Python None.
        fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
            Ok(self.py.None())
        }
        /// Serialize present evidence without introducing an additional wrapper.
        fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<Self::Ok, Self::Error> {
            value.serialize(self)
        }
        /// Represent a native unit value as None.
        fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
            self.serialize_none()
        }
        /// Represent an empty native marker as None.
        fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
            self.serialize_none()
        }
        /// Copy the enum tag as the native type serializes it.
        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _index: u32,
            variant: &'static str,
        ) -> Result<Self::Ok, Self::Error> {
            self.serialize_str(variant)
        }
        /// Preserve the wrapped native value's numerical domain.
        fn serialize_newtype_struct<T: Serialize + ?Sized>(
            self,
            _name: &'static str,
            value: &T,
        ) -> Result<Self::Ok, Self::Error> {
            value.serialize(self)
        }
        /// Represent a tagged native payload as a one-entry dictionary.
        fn serialize_newtype_variant<T: Serialize + ?Sized>(
            self,
            _name: &'static str,
            _index: u32,
            variant: &'static str,
            value: &T,
        ) -> Result<Self::Ok, Self::Error> {
            let output = PyDict::new(self.py);
            output.set_item(
                variant,
                value.serialize(Serializer {
                    py: self.py,
                    skip: &[],
                })?,
            )?;
            Ok(output.into_any().unbind())
        }
        /// Build a copied Python sequence from native elements.
        fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
            Ok(Sequence {
                py: self.py,
                values: PyList::empty(self.py),
                tag: None,
            })
        }
        /// Preserve native tuple element order as a copied list.
        fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
            self.serialize_seq(Some(len))
        }
        /// Preserve native tuple-struct element order as a copied list.
        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            len: usize,
        ) -> Result<Self::SerializeTupleStruct, Self::Error> {
            self.serialize_seq(Some(len))
        }
        /// Retain a tuple enum's tag and ordered native payload.
        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _index: u32,
            variant: &'static str,
            len: usize,
        ) -> Result<Self::SerializeTupleVariant, Self::Error> {
            let mut sequence = self.serialize_seq(Some(len))?;
            sequence.tag = Some(variant.to_owned());
            Ok(sequence)
        }
        /// Build a copied mapping and retain the pending serialized key.
        fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
            self.serialize_struct("", 0)
        }
        /// Retain native field names; ndarray arrays receive a typed copied conversion at completion.
        fn serialize_struct(
            self,
            name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStruct, Self::Error> {
            Ok(Mapping {
                py: self.py,
                values: PyDict::new(self.py),
                key: None,
                name,
                dtype: None,
                typed: None,
                skip: self.skip,
                tag: None,
            })
        }
        /// Retain a struct enum's tag and copied named fields.
        fn serialize_struct_variant(
            self,
            name: &'static str,
            _index: u32,
            variant: &'static str,
            len: usize,
        ) -> Result<Self::SerializeStructVariant, Self::Error> {
            let mut mapping = self.serialize_struct(name, len)?;
            mapping.tag = Some(variant.to_owned());
            Ok(mapping)
        }
    }
    impl Sequence<'_> {
        /// Copy one serialized sequence entry into the output list.
        fn push<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
            self.values.append(value.serialize(Serializer {
                py: self.py,
                skip: &[],
            })?)?;
            Ok(())
        }
        /// Finish a plain or tagged sequence without retaining native references.
        fn finish(self) -> Result<Py<PyAny>, Error> {
            if let Some(tag) = self.tag {
                let output = PyDict::new(self.py);
                output.set_item(tag, self.values)?;
                Ok(output.into_any().unbind())
            } else {
                Ok(self.values.into_any().unbind())
            }
        }
    }
    macro_rules! sequence_trait {
        ($trait:ident, $method:ident) => {
            impl $trait for Sequence<'_> {
                type Ok = Py<PyAny>;
                type Error = Error;
                #[doc = "Copy the next ordered native value into Python."]
                fn $method<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
                    self.push(value)
                }
                #[doc = "Finish the independent Python sequence."]
                fn end(self) -> Result<Self::Ok, Error> {
                    self.finish()
                }
            }
        };
    }
    sequence_trait!(SerializeSeq, serialize_element);
    sequence_trait!(SerializeTuple, serialize_element);
    sequence_trait!(SerializeTupleStruct, serialize_field);
    sequence_trait!(SerializeTupleVariant, serialize_field);
    impl Mapping<'_> {
        /// Retain field names and identify ndarray element types even when a zero axis produces no elements.
        ///
        /// A field named in `skip` becomes a None placeholder. The `data` field of a float64 or
        /// Boolean ndarray goes into a typed buffer; other fields become Python values.
        fn field<T: Serialize + ?Sized>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), Error> {
            if self.skip.contains(&key) {
                self.values.set_item(key, self.py.None())?;
                return Ok(());
            }
            if self.name == "Array" && key == "data" {
                let native_type = std::any::type_name::<T>();
                let scalar = native_type.split("Sequence<").nth(1).and_then(|part| {
                    part.split(',')
                        .map(str::trim)
                        .find(|part| !part.starts_with('\''))
                });
                self.dtype = Some(match scalar {
                    Some("f64") => "float64",
                    Some("f32") => "float32",
                    Some("bool") => "bool",
                    Some("usize") => "uintp",
                    Some("isize") => "intp",
                    Some("u64") => "uint64",
                    Some("i64") => "int64",
                    Some("u32") => "uint32",
                    Some("i32") => "int32",
                    Some("u8") => "uint8",
                    Some("i8") => "int8",
                    _ => {
                        return Err(Error(PyRuntimeError::new_err(format!(
                            "unsupported native ndarray element type: {native_type}"
                        ))));
                    }
                });
                if let Some(dtype) = self.dtype
                    && let Some(typed) = TypedData::collect(dtype, value)?
                {
                    self.typed = Some(typed);
                    return Ok(());
                }
            }
            self.values.set_item(
                key,
                value.serialize(Serializer {
                    py: self.py,
                    skip: &[],
                })?,
            )?;
            Ok(())
        }
        /// Restore ndarray dtype and exact shape with an owned NumPy copy; otherwise finish the native record.
        ///
        /// A typed float64 or Boolean buffer fills a new NumPy array directly. Other element
        /// types pass their Python list through `numpy.array(..., dtype=..., copy=True)`,
        /// `reshape`, and `copy`. Both paths give a NumPy-owned C-order array of the recorded shape.
        fn finish(self) -> Result<Py<PyAny>, Error> {
            if self.name == "Array"
                && let Some(typed) = self.typed
            {
                let shape: Vec<usize> = self
                    .values
                    .get_item("dim")?
                    .ok_or_else(|| Error(PyRuntimeError::new_err("missing ndarray shape")))?
                    .extract()?;
                return typed.into_numpy(self.py, &shape);
            }
            if self.name == "Array" {
                let numpy = PyModule::import(self.py, "numpy")?;
                let keywords = PyDict::new(self.py);
                keywords.set_item(
                    "dtype",
                    self.dtype
                        .ok_or_else(|| Error(PyRuntimeError::new_err("missing ndarray dtype")))?,
                )?;
                keywords.set_item("copy", true)?;
                let data = self
                    .values
                    .get_item("data")?
                    .ok_or_else(|| Error(PyRuntimeError::new_err("missing ndarray data")))?;
                let shape = self
                    .values
                    .get_item("dim")?
                    .ok_or_else(|| Error(PyRuntimeError::new_err("missing ndarray shape")))?;
                let array = numpy
                    .getattr("array")?
                    .call((data,), Some(&keywords))?
                    .call_method1("reshape", (shape,))?
                    .call_method0("copy")?;
                return Ok(array.unbind());
            }
            if let Some(tag) = self.tag {
                let output = PyDict::new(self.py);
                output.set_item(tag, self.values)?;
                Ok(output.into_any().unbind())
            } else {
                Ok(self.values.into_any().unbind())
            }
        }
    }
    impl SerializeStruct for Mapping<'_> {
        type Ok = Py<PyAny>;
        type Error = Error;
        /// Copy a named native field without changing scalar domains.
        fn serialize_field<T: Serialize + ?Sized>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), Error> {
            self.field(key, value)
        }
        /// Finish the typed record or copied ndarray.
        fn end(self) -> Result<Self::Ok, Error> {
            self.finish()
        }
    }
    impl SerializeStructVariant for Mapping<'_> {
        type Ok = Py<PyAny>;
        type Error = Error;
        /// Copy one named field of a tagged native payload.
        fn serialize_field<T: Serialize + ?Sized>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), Error> {
            self.field(key, value)
        }
        /// Finish the tagged native payload.
        fn end(self) -> Result<Self::Ok, Error> {
            self.finish()
        }
    }
    impl SerializeMap for Mapping<'_> {
        type Ok = Py<PyAny>;
        type Error = Error;
        /// Retain the current native key until its value arrives.
        fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Error> {
            self.key = Some(key.serialize(Serializer {
                py: self.py,
                skip: &[],
            })?);
            Ok(())
        }
        /// Pair a native value with its preceding independent Python key.
        fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
            let key = self
                .key
                .take()
                .ok_or_else(|| Error(PyRuntimeError::new_err("mapping value has no key")))?;
            self.values.set_item(
                key,
                value.serialize(Serializer {
                    py: self.py,
                    skip: &[],
                })?,
            )?;
            Ok(())
        }
        /// Finish the copied native mapping.
        fn end(self) -> Result<Self::Ok, Error> {
            self.finish()
        }
    }
}
