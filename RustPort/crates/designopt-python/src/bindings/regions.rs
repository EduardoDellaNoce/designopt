//! Native candidate geometry and copied region evidence for Python workflows.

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

/// Preserve invalid input as ValueError and attach the native status to unavailable geometry.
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
                    .setattr("geometry_status", enum_name(&format!("{status:?}")));
            });
            error
        }
    }
}

/// Normalize native enum tags only; preserve arbitrary string data without changes.
fn enum_name(value: &str) -> String {
    let mut output = String::new();
    for (index, character) in value.chars().enumerate() {
        if character == '-' {
            output.push('_');
        } else {
            if index > 0 && character.is_ascii_uppercase() {
                output.push('_');
            }
            output.push(character.to_ascii_lowercase());
        }
    }
    output
}

/// Parse optional geometry caps with strict integer controls. None disables each cap.
pub(super) fn geometry_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<GeometryWorkPolicy> {
    let mut options = GeometryWorkPolicy::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "maximum_facets" => options.maximum_facets = checked_extract(&value)?,
                "maximum_cells" => options.maximum_cells = checked_extract(&value)?,
                "maximum_candidates" => options.maximum_candidates = checked_extract(&value)?,
                "maximum_linear_programs" => {
                    options.maximum_linear_programs = checked_extract(&value)?
                }
                "maximum_linear_program_iterations" => {
                    options.maximum_linear_program_iterations = checked_extract(&value)?
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown geometry option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Parse rejection work caps and optional evidence controls without changing native defaults.
pub(super) fn sampling_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<RegionSamplingOptions> {
    let mut options = RegionSamplingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "maximum_proposals" => options.maximum_proposals = checked_extract(&value)?,
                "maximum_batches" => options.maximum_batches = checked_extract(&value)?,
                "batch_size" => options.batch_size = checked_extract(&value)?,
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

/// Parse exact-or-estimated measure controls with explicit sample count, seed, and work cap.
pub(super) fn measure_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<MeasureOptions> {
    let mut options = MeasureOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "number_samples" => options.number_samples = checked_extract(&value)?,
                "seed" => options.seed = checked_extract(&value)?,
                "maximum_evaluations" => options.maximum_evaluations = checked_extract(&value)?,
                "prefer_exact" => options.prefer_exact = checked_extract(&value)?,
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

/// Immutable checked native geometry with finite, positive-width domain metadata.
/// Use box_region(), fit_box(), fit_hull(), planar(), or corner_removal() to construct concrete geometry.
/// Membership labels are authoritative. Scores rank points and need not be physical distances.
/// Dynamic geometry can accept points outside its domain metadata and retains an optional containment certificate.
#[pyclass(
    name = "CandidateRegion",
    frozen,
    unsendable,
    module = "designopt_rust"
)]
#[derive(Clone)]
pub(super) struct PyCandidateRegion {
    pub(super) inner: Region,
}

#[pymethods]
impl PyCandidateRegion {
    /// Compare matching-domain geometry using native exact box, convex Hausdorff, or canonical corner-face rules.
    /// Return complete/unavailable evidence and actual geometry work. A work cap never becomes false zero change.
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

    /// Check complete native containment under explicit reconstruction and linear-program work caps.
    /// Matching convex domains use native solver tolerances. Mixed corner/convex comparisons are invalid.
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
    /// Fit the tight inclusive box of inside finite evidence rows; retain the original aligned labels.
    #[staticmethod]
    fn fit_box(domain: &PyDesignBox, samples: RealArray2, inside: BooleanArray1) -> PyResult<Self> {
        Ok(Self {
            inner: Region::BoundingBox(
                BoundingBoxRegion::fit(domain.inner.clone(), samples.as_array(), inside.0.view())
                    .map_err(region_error)?,
            ),
        })
    }
    /// Construct a domain box or a contained candidate box. Fixed candidate coordinates are valid.
    #[staticmethod]
    #[pyo3(signature = (domain, candidate=None))]
    fn box_region(domain: &PyDesignBox, candidate: Option<&PyDesignBox>) -> PyResult<Self> {
        let region = if let Some(candidate) = candidate {
            BoundingBoxRegion::from_box(domain.inner.clone(), candidate.inner.clone())
        } else {
            BoundingBoxRegion::new(domain.inner.clone())
        }
        .map_err(region_error)?;
        Ok(Self {
            inner: Region::BoundingBox(region),
        })
    }

    /// Fit a full-dimensional convex hull to finite rows marked inside by aligned Boolean labels.
    /// Degenerate evidence or exceeded geometry caps raise a geometry-status RuntimeError.
    #[staticmethod]
    #[pyo3(signature = (domain, samples, inside, *, geometry_work=None))]
    fn fit_hull(
        domain: &PyDesignBox,
        samples: RealArray2,
        inside: BooleanArray1,
        geometry_work: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Region::ConvexHull(
                ConvexHullRegion::fit(
                    domain.inner.clone(),
                    samples.as_array(),
                    inside.0.view(),
                    &geometry_options(geometry_work)?,
                )
                .map_err(region_error)?,
            ),
        })
    }

    /// Intersect a box with inclusive half-spaces, each supplied as (anchor, inward_normal, normalization).
    #[staticmethod]
    #[pyo3(signature = (domain, cuts, *, candidate=None, variant_score=false))]
    fn planar(
        domain: &PyDesignBox,
        cuts: &Bound<'_, PyAny>,
        candidate: Option<&PyDesignBox>,
        #[pyo3(from_py_with = checked_extract)] variant_score: bool,
    ) -> PyResult<Self> {
        let mut parsed = Vec::new();
        for value in cuts.try_iter()? {
            let (anchor, normal, scale): (RealArray1, RealArray1, RealArray1) = value?.extract()?;
            parsed.push(PlanarCut::new(anchor.0, normal.0, scale.0).map_err(region_error)?);
        }
        let region = PlanarRegion::from_box(
            domain.inner.clone(),
            candidate.map_or_else(|| domain.inner.clone(), |value| value.inner.clone()),
            parsed,
        )
        .map_err(region_error)?
        .with_variant_score(variant_score);
        Ok(Self {
            inner: Region::Planar(region),
        })
    }

    /// Remove open orthants, each supplied as (finite_anchor, Boolean_direction_vector).
    /// True removes above the anchor. Equality stays inside. Numeric direction labels are invalid.
    #[staticmethod]
    #[pyo3(signature = (domain, cuts, *, candidate=None, variant_score=false))]
    fn corner_removal(
        domain: &PyDesignBox,
        cuts: &Bound<'_, PyAny>,
        candidate: Option<&PyDesignBox>,
        #[pyo3(from_py_with = checked_extract)] variant_score: bool,
    ) -> PyResult<Self> {
        let mut parsed = Vec::new();
        for value in cuts.try_iter()? {
            let (anchor, directions): (RealArray1, BooleanArray1) = value?.extract()?;
            parsed.push(CornerCut::new(anchor.0, directions.0).map_err(region_error)?);
        }
        let region = CornerRemovalRegion::from_box(
            domain.inner.clone(),
            candidate.map_or_else(|| domain.inner.clone(), |value| value.inner.clone()),
            parsed,
        )
        .map_err(region_error)?
        .with_variant_score(variant_score);
        Ok(Self {
            inner: Region::CornerRemoval(region),
        })
    }

    /// Return the concrete native geometry name in snake_case.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            Region::BoundingBox(_) => "bounding_box",
            Region::ConvexHull(_) => "convex_hull",
            Region::Planar(_) => "planar",
            Region::CornerRemoval(_) => "corner_removal",
            Region::Dynamic(_) => "dynamic",
        }
    }

    /// Return an independent immutable copy of the declared finite domain metadata.
    /// Inspect membership_box for a certified containing box.
    #[getter]
    fn bounds(&self) -> PyDesignBox {
        PyDesignBox {
            inner: self.inner.bounds().clone(),
        }
    }

    /// Return an immutable proposal box. Its points still need region membership checks.
    /// The proposal box does not certify that every accepted point lies inside it.
    #[getter]
    fn sampling_box(&self) -> PyDesignBox {
        PyDesignBox {
            inner: self.inner.sampling_box().clone(),
        }
    }

    /// Return a certified containing box, or None when no finite membership containment certificate is declared.
    /// A proposal box alone does not prove that every accepted design lies inside it.
    #[getter]
    fn membership_box(&self) -> Option<PyDesignBox> {
        self.inner.membership_box().map(|inner| PyDesignBox {
            inner: inner.clone(),
        })
    }

    /// Return retained sample, inside, and shape arrays, or None when evidence is unavailable.
    #[getter]
    fn definition(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .definition()
            .map(|value| to_python(py, value))
            .transpose()
    }

    /// Classify finite sample-major rows. Return aligned Boolean is_inside and real score arrays.
    fn classify(&self, py: Python<'_>, samples: RealArray2) -> PyResult<Py<PyAny>> {
        let result = finish(self.inner.classify(samples.as_array()), &[&self.inner])?;
        to_python(py, &result)
    }

    /// Return one inclusive membership label per finite query row of the local region dimension.
    fn contains<'py>(
        &self,
        py: Python<'py>,
        samples: RealArray2,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        Ok(
            finish(self.inner.classify(samples.as_array()), &[&self.inner])?
                .is_inside
                .into_pyarray(py),
        )
    }

    /// Grow by a finite nonnegative fraction of domain widths. Return independent native geometry.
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

    /// Return exact ambient measure when available, or None when estimation is required.
    #[pyo3(signature = (*, geometry_work=None))]
    fn exact_measure(&self, geometry_work: Option<&Bound<'_, PyDict>>) -> PyResult<Option<f64>> {
        finish(
            self.inner.exact_measure(&geometry_options(geometry_work)?),
            &[&self.inner],
        )
    }
}

/// Draw feasible rows through declared native providers, rejection, or exact-chord hit-and-run with an independent seed.
/// Return partial samples, actual work counts, termination, elapsed time, and optional history.
/// Rejection draws cover the full set only with a containing proposal box. Direct provider distributions are provider-defined.
/// Finite hit-and-run chains can remain correlated.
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
    let result = match method {
        "native" => designopt_regions::sample_region(
            &region.inner,
            count,
            &mut rng,
            &sampling_options(options)?,
        ),
        "rejection" => {
            sample_rejection(&region.inner, count, &mut rng, &sampling_options(options)?)
        }
        "hit_and_run" => {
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
                        "sampling" => {
                            controls.sampling = sampling_options(Some(value.cast::<PyDict>()?))?
                        }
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
                "method must be native, rejection, or hit_and_run",
            ));
        }
    };
    let result = finish(result, &[&region.inner])?;
    to_python(py, &result)
}

/// Return exact or Monte Carlo ambient measure with actual sample counts and standard error.
/// A zero Monte Carlo estimate does not prove emptiness. None inside_count denotes exact geometry.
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

/// Register checked region geometry and native sampling/measure workflows.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCandidateRegion>()?;
    module.add_function(wrap_pyfunction!(py_sample_region, module)?)?;
    module.add_function(wrap_pyfunction!(py_estimate_measure, module)?)?;
    module.add_function(wrap_pyfunction!(region_trimming_candidates, module)?)?;
    Ok(())
}

/// Generate native planar or strict-corner cuts from finite evidence and aligned Boolean keep labels.
/// Each proposal retains its actual removal mask. Preferred keep labels do not guarantee every preferred row survives.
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
    let policy = geometry_options(geometry_work)?;
    let proposals = match kind {
        "planar" => planar_trimming_candidates(
            samples.as_array(),
            target,
            keep.0.view(),
            &super::components::planar_options(options)?,
            &policy,
        ),
        "corner_removal" => corner_removal_candidates(
            samples.as_array(),
            target,
            keep.0.view(),
            &super::components::corner_options(options)?,
            &policy,
        ),
        _ => {
            return Err(PyValueError::new_err(
                "kind must be planar or corner_removal",
            ));
        }
    }
    .map_err(region_error)?;
    to_python(py, &proposals)
}

/// Serialize native evidence directly into copied Python values, preserving nonfinite real numbers and None.
pub(super) fn to_python<T: serde::Serialize + ?Sized>(
    py: Python<'_>,
    value: &T,
) -> PyResult<Py<PyAny>> {
    value
        .serialize(evidence::Serializer { py })
        .map_err(|error| error.0)
}

/// Direct Python serialization keeps numerical evidence out of JSON's restricted real-number domain.
mod evidence {
    use super::*;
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

    pub(super) struct Serializer<'py> {
        pub(super) py: Python<'py>,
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
        tag: Option<String>,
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
        /// Normalize an enum tag, preserving arbitrary string fields elsewhere.
        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _index: u32,
            variant: &'static str,
        ) -> Result<Self::Ok, Self::Error> {
            self.serialize_str(&enum_name(variant))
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
                enum_name(variant),
                value.serialize(Serializer { py: self.py })?,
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
            sequence.tag = Some(enum_name(variant));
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
            mapping.tag = Some(enum_name(variant));
            Ok(mapping)
        }
    }
    impl Sequence<'_> {
        /// Copy one serialized sequence entry into the output list.
        fn push<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
            self.values
                .append(value.serialize(Serializer { py: self.py })?)?;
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
        fn field<T: Serialize + ?Sized>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), Error> {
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
            }
            self.values
                .set_item(key, value.serialize(Serializer { py: self.py })?)?;
            Ok(())
        }
        /// Restore ndarray dtype and exact shape with an owned NumPy copy; otherwise finish the native record.
        fn finish(self) -> Result<Py<PyAny>, Error> {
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
            self.key = Some(key.serialize(Serializer { py: self.py })?);
            Ok(())
        }
        /// Pair a native value with its preceding independent Python key.
        fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
            let key = self
                .key
                .take()
                .ok_or_else(|| Error(PyRuntimeError::new_err("mapping value has no key")))?;
            self.values
                .set_item(key, value.serialize(Serializer { py: self.py })?)?;
            Ok(())
        }
        /// Finish the copied native mapping.
        fn end(self) -> Result<Self::Ok, Error> {
            self.finish()
        }
    }
}
