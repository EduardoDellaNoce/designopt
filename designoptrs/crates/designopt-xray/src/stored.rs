//! Inspect named observations without drawing samples or evaluating a model.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::evaluator::{convert, effective_evaluation};
use crate::projection::{marked_requirement, marker_stream};
use crate::{
    ConfigurationStamp, DesignVariable, EvaluatorMetadata, JobControl, ObservationDigest,
    PanelArrays, PanelRows, Projection, ProjectionResult, QuantityOfInterest, Result, RowLabels,
    SamplingDiagnostics, StoredRows, XRayConfig, XRayDomain, XRayError, XRayEvaluation,
};
use designopt_core::{DesignBox, DesignEvaluation};
use designopt_sso::{
    BoxMeasure, BoxOrdering, BoxSsoOptions, BoxTrimmer, box_measure_volume, label_evaluation,
    label_evaluation_with_policy, trim_box_until, trim_box_with_measure, trimming_order_with,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{Arc, OnceLock},
    time::Instant,
};

/// The source of an X-Ray projection. Stored observations require no sampler or model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum XRaySourceMode {
    /// Generate designs and evaluate their responses.
    Model,
    /// Select existing design rows and convert their direct responses.
    Stored,
}

/// Owned design rows and their direct measures: the observations of a stored source.
///
/// Coordinates are finite. Measures can be infinite, but never NaN; `+inf` marks a rejected response. Column
/// names keep the meaning of each column when the records are reordered. Designs between the rows stay untested.
///
/// The observations never change after construction, so the clones of one value share them.
/// A clone of a configuration with many stored rows therefore copies no observation, and
/// `XRayDomain` recognizes shared observations without a comparison of rows.
#[derive(Debug, Clone)]
pub struct XRaySampleData {
    columns: Arc<StoredColumns>,
    /// What serialization writes. Every value made by a constructor or a reader writes the
    /// observations. Only the configuration copies that `XRayConfig::stamp_configuration` and
    /// `XRayConfig::numerical_configuration` serialize write the digest record.
    form: SerializedForm,
}

/// The serialized form of an `XRaySampleData` value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SerializedForm {
    /// Every observation and name, as sessions and configuration files hold them.
    Observations,
    /// The `ObservationDigest` record, as configuration stamps hold it.
    Digest,
}

/// The shared observations and names of one `XRaySampleData`. The serialized form of
/// `XRaySampleData` is the serialized form of this record.
#[derive(Debug, Serialize, Deserialize)]
struct StoredColumns {
    #[serde(with = "crate::wire::matrix")]
    design_samples: Array2<f64>,
    #[serde(with = "crate::wire::matrix")]
    performance_measures: Array2<f64>,
    #[serde(with = "crate::wire::matrix")]
    physical_measures: Array2<f64>,
    variable_names: Vec<String>,
    quantity_names: Vec<String>,
    /// The shape and SHA-256 digest of the three matrices. It is computed at the first request
    /// and then shared by every clone, because the matrices never change.
    #[serde(skip)]
    digest: OnceLock<ObservationDigest>,
}

impl PartialEq for StoredColumns {
    /// Compare the observations and names. The cached digest follows from the observations,
    /// so it is not compared; one side can hold it while the other has not computed it yet.
    fn eq(&self, other: &Self) -> bool {
        self.design_samples == other.design_samples
            && self.performance_measures == other.performance_measures
            && self.physical_measures == other.physical_measures
            && self.variable_names == other.variable_names
            && self.quantity_names == other.quantity_names
    }
}

impl PartialEq for XRaySampleData {
    /// Compare observations and names value by value. Shared observations are equal without a
    /// comparison of rows, because no observation changes after construction.
    fn eq(&self, other: &Self) -> bool {
        self.shares_observations_with(other) || self.columns == other.columns
    }
}

impl Serialize for XRaySampleData {
    /// Serialize the observations and names, or for a stamp copy the digest record.
    /// Sharing does not change the serialized form.
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match self.form {
            SerializedForm::Observations => self.columns.serialize(serializer),
            SerializedForm::Digest => self.observation_digest().serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for XRaySampleData {
    /// Read the observations and names into a new value that no other value shares.
    /// A digest record is not observations, so it is an error.
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        StoredColumns::deserialize(deserializer).map(XRaySampleData::from_columns)
    }
}

impl XRaySampleData {
    /// Copy design rows and their row-aligned direct measures.
    ///
    /// The performance measures need at least one column. `None` or zero physical columns means no physical
    /// feasibility requirement. Each name list holds one unique, nonblank name per column, or is empty: empty
    /// columns bind to the record order of the first domain.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when [`validate`](Self::validate) rejects the copy.
    pub fn new(
        design_samples: ArrayView2<'_, f64>,
        performance_measures: ArrayView2<'_, f64>,
        physical_measures: Option<ArrayView2<'_, f64>>,
        variable_names: Vec<String>,
        quantity_names: Vec<String>,
    ) -> Result<Self> {
        let result = Self::from_columns(StoredColumns {
            design_samples: design_samples.to_owned(),
            performance_measures: performance_measures.to_owned(),
            physical_measures: physical_measures.map_or_else(
                || Array2::zeros((design_samples.nrows(), 0)),
                |values| values.to_owned(),
            ),
            variable_names,
            quantity_names,
            digest: OnceLock::new(),
        });
        result.validate()?;
        Ok(result)
    }

    /// Wrap new observations in a value that no other value shares and that serializes them.
    fn from_columns(columns: StoredColumns) -> Self {
        Self {
            columns: Arc::new(columns),
            form: SerializedForm::Observations,
        }
    }

    /// Return the shape of the observations and the SHA-256 digest of their exact bits.
    ///
    /// The first call reads every value once; later calls, also on clones, return the kept record.
    /// `XRayDomain::new` makes the first call, so the stamps of a domain do not pay it.
    /// Equal digests identify equal observations (see [`ObservationDigest`] for the collision bound).
    pub fn observation_digest(&self) -> &ObservationDigest {
        let columns = &self.columns;
        columns.digest.get_or_init(|| {
            ObservationDigest::of(
                columns.design_samples.view(),
                columns.performance_measures.view(),
                columns.physical_measures.view(),
            )
        })
    }

    /// Return a clone that serializes as its `ObservationDigest` record instead of every value.
    /// It shares the observations. Only the stamp texts of a configuration use this form.
    pub(crate) fn digest_form(&self) -> Self {
        Self {
            columns: Arc::clone(&self.columns),
            form: SerializedForm::Digest,
        }
    }

    /// Check the value domains, the row alignment, and the optional names.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for zero rows or design columns, a nonfinite coordinate, zero performance columns, a
    /// measure matrix with another row count, a NaN measure, or a name list that is not empty and does not hold
    /// one unique, nonblank name per column.
    pub fn validate(&self) -> Result<()> {
        let rows = self.columns.design_samples.nrows();
        if rows == 0
            || self.columns.design_samples.ncols() == 0
            || self
                .columns
                .design_samples
                .iter()
                .any(|value| !value.is_finite())
            || self.columns.performance_measures.nrows() != rows
            || self.columns.performance_measures.ncols() == 0
            || self.columns.physical_measures.nrows() != rows
            || self
                .columns
                .performance_measures
                .iter()
                .chain(&self.columns.physical_measures)
                .any(|value| value.is_nan())
        {
            return Err(invalid(
                "stored designs must be nonempty finite rows; direct measures must align and exclude NaN",
            ));
        }
        column_names(
            &self.columns.variable_names,
            self.columns.design_samples.ncols(),
            false,
        )?;
        column_names(
            &self.columns.quantity_names,
            self.columns.performance_measures.ncols(),
            false,
        )?;
        Ok(())
    }

    /// Return whether `other` is a clone of this value, so both hold the same observations and names.
    /// The check compares no row. False does not mean that the observations differ.
    pub(crate) fn shares_observations_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.columns, &other.columns)
    }

    /// Return the positive number of observations. No response is inferred between these rows.
    pub fn number_rows(&self) -> usize {
        self.columns.design_samples.nrows()
    }

    /// Borrow immutable design coordinates in stored column order.
    pub fn design_samples(&self) -> ArrayView2<'_, f64> {
        self.columns.design_samples.view()
    }

    /// Borrow immutable direct performance measures in stored column order.
    pub fn performance_measures(&self) -> ArrayView2<'_, f64> {
        self.columns.performance_measures.view()
    }

    /// Borrow immutable physical measures. A zero-column matrix means no physical requirements.
    pub fn physical_measures(&self) -> ArrayView2<'_, f64> {
        self.columns.physical_measures.view()
    }

    /// Borrow the names bound to design columns, or an empty slice before first domain use.
    pub fn variable_names(&self) -> &[String] {
        &self.columns.variable_names
    }

    /// Borrow the names bound to performance columns, or an empty slice before first domain use.
    pub fn quantity_names(&self) -> &[String] {
        &self.columns.quantity_names
    }

    /// Copy the observations with the design and performance columns in the order of the given names.
    ///
    /// Unnamed columns bind to the names in their existing order. The physical columns keep their order.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when [`validate`](Self::validate) fails, when a name list does not hold one unique,
    /// nonblank name per column, or when a name is not a stored column name.
    pub fn aligned(&self, variables: &[String], quantities: &[String]) -> Result<Self> {
        self.validate()?;
        column_names(variables, self.columns.design_samples.ncols(), true)?;
        column_names(quantities, self.columns.performance_measures.ncols(), true)?;
        let order = |source: &[String], requested: &[String]| -> Result<Vec<usize>> {
            if source.is_empty() {
                return Ok((0..requested.len()).collect());
            }
            requested
                .iter()
                .map(|name| {
                    source.iter().position(|old| old == name).ok_or_else(|| {
                        invalid("stored column names must match the variable and quantity records")
                    })
                })
                .collect()
        };
        let c = &self.columns;
        Ok(Self::from_columns(StoredColumns {
            design_samples: c
                .design_samples
                .select(Axis(1), &order(&c.variable_names, variables)?),
            performance_measures: c
                .performance_measures
                .select(Axis(1), &order(&c.quantity_names, quantities)?),
            physical_measures: c.physical_measures.clone(),
            variable_names: variables.to_vec(),
            quantity_names: quantities.to_vec(),
            digest: OnceLock::new(),
        }))
    }

    /// Check every stored value with `validate`, then require names and widths to match the
    /// installed configuration, including physical channels.
    pub(crate) fn validate_for_config(&self, config: &XRayConfig) -> Result<()> {
        self.validate()?;
        self.validate_columns_for_config(config)
    }

    /// Require names and widths to match the configuration, including physical channels, without a
    /// scan of the stored values. Use it only for observations that passed `validate` before.
    pub(crate) fn validate_columns_for_config(&self, config: &XRayConfig) -> Result<()> {
        let variables: Vec<String> = config
            .variables
            .iter()
            .map(|item| item.name.clone())
            .collect();
        let quantities: Vec<String> = config
            .quantities
            .iter()
            .map(|item| item.name.clone())
            .collect();
        if self.columns.variable_names != variables
            || self.columns.quantity_names != quantities
            || self.columns.physical_measures.ncols() != config.physical_quantities.len()
        {
            return Err(invalid(
                "stored columns must align with all declared variables and quantities",
            ));
        }
        Ok(())
    }
}

/// Okabe-Ito colorblind-safe palette in eight-bit RGB, in the published order: black, orange, sky blue,
/// bluish green, yellow, blue, vermilion, and reddish purple.
/// The first entry is black. [`XRayDomain::from_stored_data`] assigns these colors to quantities in order, and repeats
/// them.
pub const OKABE_ITO: [[u8; 3]; 8] = [
    [0, 0, 0],
    [230, 159, 0],
    [86, 180, 233],
    [0, 158, 115],
    [240, 228, 66],
    [0, 114, 178],
    [213, 94, 0],
    [204, 121, 167],
];

/// Optional overrides for [`XRayDomain::from_stored_data`]. `Default` selects every default.
#[derive(Debug, Clone, Default)]
pub struct StoredDataOptions {
    /// The finite outer box. Default (`None`): each observed range, extended by 2 percent of the range at each
    /// end; a constant column gets the half-width `max(|value|, 1) / 2`.
    pub design_space: Option<DesignBox>,
    /// The selected box. Default (`None`): the design space.
    pub solution_box: Option<DesignBox>,
    /// One inclusive lower measure limit per quantity. Default (`None`): negative infinity, no lower requirement.
    pub quantity_lower: Option<Vec<f64>>,
    /// One inclusive upper measure limit per quantity. Default (`None`): positive infinity, no upper requirement.
    pub quantity_upper: Option<Vec<f64>>,
    /// One violation color per quantity. Default (`None`): [`OKABE_ITO`], repeated.
    pub quantity_colors: Option<Vec<[u8; 3]>>,
    /// The projection pairs. Default (`None`): all unordered pairs of variables.
    pub desired_pairs: Option<Vec<[usize; 2]>>,
}

/// Return the default design space of stored design rows as lower and upper bounds.
///
/// Each end moves outward by 2 percent of the observed range. A constant column has no range,
/// so it gets the half-width `max(|value|, 1) / 2`. A design space needs a nonzero width.
/// The margin is `0.02 * upper - 0.02 * lower`, so a range wider than the largest float does not overflow.
/// Each bound is clipped to the finite float range, also when the data lie next to it.
/// Input: finite rows, one column per variable. Output: two vectors with one finite bound per column.
fn default_design_space(samples: ArrayView2<'_, f64>) -> (Array1<f64>, Array1<f64>) {
    let columns = samples.ncols();
    let mut lower = Array1::zeros(columns);
    let mut upper = Array1::zeros(columns);
    for (column, values) in samples.columns().into_iter().enumerate() {
        let low = values.iter().copied().fold(f64::INFINITY, f64::min);
        let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let margin = if high == low {
            low.abs().max(1.0) / 2.0
        } else {
            0.02 * high - 0.02 * low
        };
        lower[column] = (low - margin).max(-f64::MAX);
        upper[column] = (high + margin).min(f64::MAX);
    }
    (lower, upper)
}

impl XRayDomain {
    /// Build a stored-data domain from observations, with defaults for everything that the data do not fix.
    ///
    /// The domain has no model. Missing column names become `x1`, `x2`, ... and `q1`, `q2`, .... The design
    /// space, solution box, limits, colors, and pairs follow [`StoredDataOptions`]. The default bounds make the
    /// end points of the data visible; they do not establish behavior between observed designs.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `data` fails [`XRaySampleData::validate`]; a bound, limit, or color list does not
    /// hold one entry per variable or quantity; a variable or quantity record is invalid (for example a design
    /// width that is not finite after clipping); or the configuration fails validation.
    pub fn from_stored_data(data: XRaySampleData, options: &StoredDataOptions) -> Result<Self> {
        data.validate()?;
        let variables = data.variable_names().to_vec();
        let variable_names: Vec<String> = if variables.is_empty() {
            (1..=data.design_samples().ncols())
                .map(|index| format!("x{index}"))
                .collect()
        } else {
            variables
        };
        let quantities = data.quantity_names().to_vec();
        let quantity_names: Vec<String> = if quantities.is_empty() {
            (1..=data.performance_measures().ncols())
                .map(|index| format!("q{index}"))
                .collect()
        } else {
            quantities
        };
        let (default_lower, default_upper) = default_design_space(data.design_samples());
        let (space_lower, space_upper) = match &options.design_space {
            Some(space) => (space.lower().to_owned(), space.upper().to_owned()),
            None => (default_lower, default_upper),
        };
        let (box_lower, box_upper) = match &options.solution_box {
            Some(selected) => (selected.lower().to_owned(), selected.upper().to_owned()),
            None => (space_lower.clone(), space_upper.clone()),
        };
        if [&space_lower, &box_lower]
            .iter()
            .any(|bound| bound.len() != variable_names.len())
        {
            return Err(invalid(
                "stored-data bounds need one coordinate per design variable",
            ));
        }
        let per_quantity = |values: &Option<Vec<f64>>, default: f64| -> Result<Vec<f64>> {
            match values {
                None => Ok(vec![default; quantity_names.len()]),
                Some(values) if values.len() == quantity_names.len() => Ok(values.clone()),
                Some(_) => Err(invalid("quantity limits need one value per quantity")),
            }
        };
        let lower_limits = per_quantity(&options.quantity_lower, f64::NEG_INFINITY)?;
        let upper_limits = per_quantity(&options.quantity_upper, f64::INFINITY)?;
        if options
            .quantity_colors
            .as_ref()
            .is_some_and(|colors| colors.len() != quantity_names.len())
        {
            return Err(invalid("quantity colors need one color per quantity"));
        }
        let variable_records = variable_names
            .iter()
            .enumerate()
            .map(|(index, name)| {
                DesignVariable::new(
                    name,
                    space_lower[index],
                    space_upper[index],
                    box_lower[index],
                    box_upper[index],
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let quantity_records = quantity_names
            .iter()
            .enumerate()
            .map(|(index, name)| {
                let mut quantity =
                    QuantityOfInterest::new(name, lower_limits[index], upper_limits[index])?;
                quantity.violation_color = match &options.quantity_colors {
                    Some(colors) => colors[index],
                    None => OKABE_ITO[index % OKABE_ITO.len()],
                };
                Ok(quantity)
            })
            .collect::<Result<Vec<_>>>()?;
        let config = match &options.desired_pairs {
            Some(pairs) => {
                XRayConfig::with_pairs(variable_records, quantity_records, "stored", pairs.clone())?
            }
            None => XRayConfig::new(variable_records, quantity_records, "stored")?,
        };
        Self::from_samples(config, data)
    }
}

/// Return the stored rows that projection `pair` shows, in ascending order.
///
/// A row is eligible when every coordinate lies in the design space and every hidden coordinate (outside the
/// pair) lies in the solution box. Duplicate observations stay.
///
/// # Errors
///
/// `InvalidInput` for a configuration without stored observations, observations that do not match the
/// records, or a pair without two distinct variable indices in range.
pub fn projection_row_indices(config: &XRayConfig, pair: [usize; 2]) -> Result<Vec<usize>> {
    let data = validated_stored_data(config)?;
    eligible_rows(data, config, pair)
}

/// Return the rows of `projection_row_indices` for every configured pair, in pair order.
/// The stored arrays are validated once, not once per pair, because the pairs share one data set.
pub(crate) fn pair_row_indices(config: &XRayConfig) -> Result<Vec<Vec<usize>>> {
    let data = validated_stored_data(config)?;
    rows_of_pairs(data, config)
}

/// Return the eligible rows of every configured pair, in pair order, with one pass over the rows.
/// Input: observations that passed `XRaySampleData::validate_for_config` for `config`.
/// Output: one ascending row-index list per pair of `config.projection_pairs()`.
///
/// Behavior: the lists equal those of `eligible_rows` for each pair, but each row is tested once,
/// not once per pair. The cost is O(rows x variables + output) instead of O(pairs x rows x variables).
///
/// Theory: a row is eligible for a pair when every coordinate lies in the design space and each
/// coordinate outside the pair lies in the solution box. So the coordinates outside the box must
/// all belong to the pair. A pair holds two distinct variables. A row with no coordinate outside
/// the box is eligible for every pair. A row with one, `k`, is eligible for each pair that shows
/// `k`. A row with two is eligible for the pairs of exactly these two variables, in either axis
/// order. A row with three or more is eligible for no pair. Rows are visited in ascending order,
/// so each list stays ascending.
pub(crate) fn rows_of_pairs(data: &XRaySampleData, config: &XRayConfig) -> Result<Vec<Vec<usize>>> {
    let pairs = config.projection_pairs();
    let variables = config.variables.len();
    if pairs
        .iter()
        .any(|pair| pair[0] == pair[1] || pair.iter().any(|index| *index >= variables))
    {
        return Err(invalid(
            "projection pair requires two distinct valid variable indices",
        ));
    }
    // The pairs that show each variable, and the pairs of each unordered variable couple.
    let mut showing: Vec<Vec<usize>> = vec![Vec::new(); variables];
    let mut couples: BTreeMap<[usize; 2], Vec<usize>> = BTreeMap::new();
    for (index, &[a, b]) in pairs.iter().enumerate() {
        showing[a].push(index);
        showing[b].push(index);
        couples.entry([a.min(b), a.max(b)]).or_default().push(index);
    }
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); pairs.len()];
    let mut outside = Vec::with_capacity(3);
    'rows: for row in 0..data.number_rows() {
        outside.clear();
        for (column, variable) in config.variables.iter().enumerate() {
            let value = data.columns.design_samples[(row, column)];
            if !(value >= variable.lower && value <= variable.upper) {
                continue 'rows;
            }
            if !(value >= variable.box_lower && value <= variable.box_upper) {
                if outside.len() == 2 {
                    continue 'rows;
                }
                outside.push(column);
            }
        }
        let eligible: &[usize] = match outside.as_slice() {
            [] => {
                for list in &mut rows {
                    list.push(row);
                }
                continue;
            }
            [k] => &showing[*k],
            [k, m] => couples.get(&[*k, *m]).map_or(&[], Vec::as_slice),
            _ => unreachable!("a row with three coordinates outside the box is skipped"),
        };
        for &pair in eligible {
            rows[pair].push(row);
        }
    }
    Ok(rows)
}

/// Return the stored observations of a configuration after the checks of `XRaySampleData::validate_for_config`.
fn validated_stored_data(config: &XRayConfig) -> Result<&XRaySampleData> {
    let data = config
        .sample_data
        .as_ref()
        .ok_or_else(|| invalid("stored projection requires sample_data"))?;
    data.validate_for_config(config)?;
    Ok(data)
}

/// Select the eligible rows of one pair from validated stored observations.
/// A row is eligible when every coordinate lies in the design space and each hidden coordinate
/// (a coordinate outside the pair) also lies in the selected solution box. Input: two distinct valid variable indices.
fn eligible_rows(
    data: &XRaySampleData,
    config: &XRayConfig,
    pair: [usize; 2],
) -> Result<Vec<usize>> {
    if pair[0] == pair[1] || pair.iter().any(|index| *index >= config.variables.len()) {
        return Err(invalid(
            "projection pair requires two distinct valid variable indices",
        ));
    }
    Ok((0..data.number_rows())
        .filter(|&row| {
            config
                .variables
                .iter()
                .enumerate()
                .all(|(column, variable)| {
                    let value = data.columns.design_samples[(row, column)];
                    value >= variable.lower
                        && value <= variable.upper
                        && (pair.contains(&column)
                            || (value >= variable.box_lower && value <= variable.box_upper))
                })
        })
        .collect())
}

/// Copy the listed rows of a matrix, in list order, into a new matrix with the same columns.
/// The result equals `matrix.select(Axis(0), rows)`. `select` builds one array view per row,
/// and that cost is larger than the copy itself for many short rows. Input: row indices below `matrix.nrows()`.
fn select_rows(matrix: ArrayView2<'_, f64>, rows: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn((rows.len(), matrix.ncols()), |(row, column)| {
        matrix[(rows[row], column)]
    })
}

/// Convert the stored measures of a domain to deficits with its limits and conversion options.
///
/// The conversion uses [`XRayConfig::performance_deficit_options`] and [`XRayConfig::physical_deficit_options`].
/// Return row-aligned deficits and raw measures. A measure of `+inf` keeps its rejection. No model runs.
///
/// # Errors
///
/// `InvalidInput` for a domain without stored observations, or observations that do not match the records.
pub fn stored_evaluation(domain: &XRayDomain) -> Result<XRayEvaluation> {
    let config = domain.config();
    let data = config
        .sample_data
        .as_ref()
        .ok_or_else(|| invalid("stored evaluation requires sample_data"))?;
    data.validate_for_config(config)?;
    Ok(XRayEvaluation {
        evaluation: stored_deficits(data, config)?,
        performance_measure: Some(data.columns.performance_measures.clone()),
        physical_measure: Some(data.columns.physical_measures.clone()),
        numeric_channels: Default::default(),
        metadata: EvaluatorMetadata::default(),
    })
}

/// Convert the stored measures of `data` to deficits with the limits, factors, and weights of `config`.
/// Input: observations that passed `XRaySampleData::validate_for_config` for `config`.
/// Output: one deficit row per stored row. The raw measures are borrowed, not copied.
/// Positive infinity keeps an explicit response rejection.
pub(crate) fn stored_deficits(
    data: &XRaySampleData,
    config: &XRayConfig,
) -> Result<DesignEvaluation> {
    Ok(DesignEvaluation::new(
        convert(
            data.columns.performance_measures.view(),
            &config.quantities,
            &config.performance_deficit_options,
        )?,
        convert(
            data.columns.physical_measures.view(),
            &config.physical_quantities,
            &config.physical_deficit_options,
        )?,
    )?)
}

/// The deficits and labels of every stored row, computed once for one stored projection result.
///
/// Every stored panel of the result indexes into this record (see `StoredRows`), so the rows and
/// their labels exist once, not once per panel. Row `i` of each array describes stored row `i`
/// of `observations`. The labels, the scores, and the markers use the activation, the limits, the
/// requirement space, and the marker criterion of the configuration of the result. The raw
/// deficits are the converted stored measures before activation. When `retain_raw_measures` is
/// true, the raw measures of a panel row are the stored measures of its source row.
///
/// The serialized form holds the deficits and labels. It does not repeat the observations or the
/// flag, because the configuration of the result holds them.
#[derive(Debug, Clone, Serialize)]
pub struct StoredEvaluation {
    /// The observations of the configuration of the result. A clone shares them.
    #[serde(skip)]
    pub observations: XRaySampleData,
    /// The `retain_raw_measures` flag of the configuration of the result.
    #[serde(skip)]
    pub retain_raw_measures: bool,
    /// The raw performance deficits, one row per stored row, before activation.
    #[serde(with = "crate::wire::matrix")]
    pub performance_deficit: Array2<f64>,
    /// The physical feasibility deficits, one row per stored row.
    #[serde(with = "crate::wire::matrix")]
    pub physical_deficit: Array2<f64>,
    /// [`RowLabels::score`](crate::RowLabels::score) of each stored row.
    #[serde(with = "crate::wire::vector")]
    pub score: Vec<f64>,
    /// [`RowLabels::is_good_performance`](crate::RowLabels::is_good_performance) of each stored row.
    pub is_good_performance: Vec<bool>,
    /// [`RowLabels::is_physically_feasible`](crate::RowLabels::is_physically_feasible) of each stored row.
    pub is_physically_feasible: Vec<bool>,
    /// [`RowLabels::is_acceptable`](crate::RowLabels::is_acceptable) of each stored row.
    pub is_acceptable: Vec<bool>,
    /// [`RowLabels::is_useful`](crate::RowLabels::is_useful) of each stored row.
    pub is_useful: Vec<bool>,
    /// [`RowLabels::model_rejected`](crate::RowLabels::model_rejected) of each stored row.
    pub model_rejected: Vec<bool>,
    /// [`RowLabels::violated_requirement`](crate::RowLabels::violated_requirement) of each stored row.
    pub violated_requirement: Vec<Option<usize>>,
}

impl StoredEvaluation {
    /// Return the labels, the score, the rejection flag, and the marker of stored row `row`.
    ///
    /// # Panics
    ///
    /// When `row` is not below the number of stored rows.
    pub fn row_labels(&self, row: usize) -> RowLabels {
        RowLabels {
            score: self.score[row],
            is_good_performance: self.is_good_performance[row],
            is_physically_feasible: self.is_physically_feasible[row],
            is_acceptable: self.is_acceptable[row],
            is_useful: self.is_useful[row],
            model_rejected: self.model_rejected[row],
            violated_requirement: self.violated_requirement[row],
        }
    }
}

/// The read form of a `StoredEvaluation`, without the observations and the flag.
#[derive(Deserialize)]
pub(crate) struct StoredEvaluationWire {
    #[serde(with = "crate::wire::matrix")]
    performance_deficit: Array2<f64>,
    #[serde(with = "crate::wire::matrix")]
    physical_deficit: Array2<f64>,
    #[serde(with = "crate::wire::vector")]
    score: Vec<f64>,
    is_good_performance: Vec<bool>,
    is_physically_feasible: Vec<bool>,
    is_acceptable: Vec<bool>,
    is_useful: Vec<bool>,
    model_rejected: Vec<bool>,
    violated_requirement: Vec<Option<usize>>,
}

impl StoredEvaluationWire {
    /// Return the evaluation with the observations and the flag of the configuration of its result.
    /// `validate_projections` checks that the arrays describe these observations.
    pub(crate) fn attach(
        self,
        observations: XRaySampleData,
        retain_raw_measures: bool,
    ) -> StoredEvaluation {
        StoredEvaluation {
            observations,
            retain_raw_measures,
            performance_deficit: self.performance_deficit,
            physical_deficit: self.physical_deficit,
            score: self.score,
            is_good_performance: self.is_good_performance,
            is_physically_feasible: self.is_physically_feasible,
            is_acceptable: self.is_acceptable,
            is_useful: self.is_useful,
            model_rejected: self.model_rejected,
            violated_requirement: self.violated_requirement,
        }
    }
}

impl StoredRows {
    /// Copy the rows of this panel into new arrays: the stored designs, deficits, labels, and the
    /// raw measures when they are retained. A stored panel has no extra channel and no batch.
    pub(crate) fn arrays(&self) -> PanelArrays {
        let source = &self.source;
        let rows = self.source_indices.as_slice();
        let pick = |flags: &[bool]| Arc::new(rows.iter().map(|&row| flags[row]).collect());
        PanelArrays {
            samples: Arc::new(select_rows(source.observations.design_samples(), rows)),
            performance_deficit: Arc::new(select_rows(source.performance_deficit.view(), rows)),
            physical_deficit: Arc::new(select_rows(source.physical_deficit.view(), rows)),
            numeric_channels: Default::default(),
            chunk_lengths: Vec::new(),
            batch_metadata: Default::default(),
            performance_measure: source.retain_raw_measures.then(|| {
                Arc::new(select_rows(
                    source.observations.performance_measures(),
                    rows,
                ))
            }),
            physical_measure: source
                .retain_raw_measures
                .then(|| Arc::new(select_rows(source.observations.physical_measures(), rows))),
            score: Arc::new(rows.iter().map(|&row| source.score[row]).collect()),
            is_good_performance: pick(&source.is_good_performance),
            is_physically_feasible: pick(&source.is_physically_feasible),
            is_acceptable: pick(&source.is_acceptable),
            is_useful: pick(&source.is_useful),
            model_rejected: pick(&source.model_rejected),
            violated_requirement: Arc::new(
                rows.iter()
                    .map(|&row| source.violated_requirement[row])
                    .collect(),
            ),
        }
    }
}

/// Compute the projections of a stored domain: label every stored row once, then give each panel the indices
/// of its eligible rows ([`projection_row_indices`]).
///
/// The result reports zero evaluator and sampler work. Empty panels are valid. The seed controls only the
/// Random marker criterion, which draws one value per marked row, in stored row order, from stream 1 of its
/// ChaCha8 generator (the marker stream of a model run); it never generates a design or a response.
///
/// The deficits, labels, and markers of a stored row do not depend on the pair, because they read only the
/// measures of the row and the configuration. So one [`StoredEvaluation`] of all rows serves every panel. A
/// panel holds only its source row indices into it, so no panel copies a stored row, and panels with the same
/// eligible rows share one index list.
///
/// # Errors
///
/// `InvalidInput` for a domain without stored observations or with invalid ones, [`XRayError::Cancelled`],
/// and [`XRayError::DeadlineExceeded`]. A stopped job returns no partial result.
pub fn compute_stored_projections(
    domain: &XRayDomain,
    seed: u64,
    control: &JobControl,
) -> Result<ProjectionResult> {
    let config = domain.config();
    config.validate()?;
    let Some(data) = config.sample_data.as_ref() else {
        return Err(invalid("stored projections require sample_data"));
    };
    let (mut plan, pair_rows) = config.stored_work_plan(rows_of_pairs(data, config)?)?;
    control.check()?;
    let start = Instant::now();
    let producing_configuration = domain.stamp_checked(control)?;
    let source = Arc::new(evaluate_stored_rows(data, config, seed)?);
    let pairs = config.projection_pairs();
    let performance_active: Vec<bool> = config
        .quantities
        .iter()
        .map(|quantity| quantity.active)
        .collect();
    let mut projections: Vec<Projection> = Vec::with_capacity(pairs.len());
    // Panels with the same eligible rows share one index list. With the default box equal to the
    // design space, every row is eligible in every panel, and all panels share one list.
    let mut shared_lists: HashMap<Arc<Vec<usize>>, Arc<Vec<usize>>> = HashMap::new();
    for (&pair, rows) in pairs.iter().zip(pair_rows) {
        control.check()?;
        let source_indices = match shared_lists.get(&rows) {
            Some(shared) => Arc::clone(shared),
            None => {
                let rows = Arc::new(rows);
                shared_lists.insert(Arc::clone(&rows), Arc::clone(&rows));
                rows
            }
        };
        projections.push(Projection {
            pair,
            performance_active: performance_active.clone(),
            rows: PanelRows::Stored(StoredRows {
                source_indices,
                source: Arc::clone(&source),
            }),
        });
        control.advance(0, 1, 0)?;
    }
    plan.numeric_channel_layout = crate::projection::numeric_layout(
        config.quantities.len(),
        config.physical_quantities.len(),
        config
            .retain_raw_measures
            .then_some(config.quantities.len()),
        config
            .retain_raw_measures
            .then_some(config.physical_quantities.len()),
        &Default::default(),
    )?;
    plan.retained_numeric_bytes =
        crate::projection::retained_numeric_bytes(&plan.numeric_channel_layout, plan.sample_count)?;
    control.check()?;
    if !domain.stamp_matches_checked(&producing_configuration, control)? {
        return Err(XRayError::StaleResult);
    }
    Ok(ProjectionResult {
        projections,
        producing_configuration,
        configuration: config.clone(),
        work_plan: plan,
        seed,
        random_algorithm: "ChaCha8Rng (rand_chacha 0.9); violation markers only".into(),
        evaluation_batches: 0,
        sampling: SamplingDiagnostics::default(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
        relabel: None,
        reused: None,
    })
}

/// Convert and label every stored row of `data` with `config`, and draw the Random markers from
/// the marker stream of `seed` (stream 1 of its ChaCha8 generator, `marker_stream`).
///
/// Input: observations that passed `XRaySampleData::validate_for_config` for `config`. Output:
/// the raw deficits, the labels of the effective deficits, the rejection flag of each row (some
/// deficit is positive infinity), and the marker of each bad row that is not rejected. The
/// effective deficits are the raw deficits when every quantity is active, so no matrix is copied
/// then. The deficits move into the result (`DesignEvaluation::into_parts`).
pub(crate) fn evaluate_stored_rows(
    data: &XRaySampleData,
    config: &XRayConfig,
    seed: u64,
) -> Result<StoredEvaluation> {
    let deficits = stored_deficits(data, config)?;
    let effective = effective_evaluation(&deficits, config)?;
    let labels = label_evaluation(&effective, config.requirement_space)?;
    let mut markers = marker_stream(seed);
    let rejected: Vec<bool> = (0..data.number_rows())
        .map(|row| {
            deficits
                .performance_deficit()
                .row(row)
                .iter()
                .chain(deficits.physical_feasibility_deficit().row(row).iter())
                .any(|value| *value == f64::INFINITY)
        })
        .collect();
    let violated: Vec<Option<usize>> = (0..data.number_rows())
        .map(|row| {
            if rejected[row] || labels.is_good_performance[row] {
                return None;
            }
            marked_requirement(
                effective.performance_deficit().row(row),
                config.marker_criterion.unwrap_or_default(),
                &mut markers,
            )
        })
        .collect();
    drop(effective);
    let (performance_deficit, physical_deficit) = deficits.into_parts();
    Ok(StoredEvaluation {
        observations: data.clone(),
        retain_raw_measures: config.retain_raw_measures,
        performance_deficit,
        physical_deficit,
        score: labels.score.to_vec(),
        is_good_performance: labels.is_good_performance.to_vec(),
        is_physically_feasible: labels.is_physically_feasible.to_vec(),
        is_acceptable: labels.is_acceptable.to_vec(),
        is_useful: labels.is_useful.to_vec(),
        model_rejected: rejected,
        violated_requirement: violated,
    })
}

/// A box chosen only from observed rows, and the evidence of its trim.
///
/// A valid row is good and physically feasible, which excludes a rejected row. The box interior does not
/// certify unobserved designs.
#[derive(Debug, Clone, Serialize)]
pub struct XRayStoredBoxResult {
    /// The trimmed box, inside `initial_box`.
    pub candidate_box: DesignBox,
    /// The extent of the valid rows inside the design space, before the trim.
    pub initial_box: DesignBox,
    /// All stored rows.
    pub number_stored_rows: usize,
    /// The valid rows inside the design space.
    pub total_valid_rows: usize,
    /// The valid rows inside `candidate_box`.
    pub number_valid_rows: usize,
    /// The rows inside `candidate_box` that are not valid.
    pub number_other_rows: usize,
    /// The trimmer reports a complete search. A pass cap that stops the search makes it false.
    pub trimming_complete: bool,
    /// The completed trimming passes. Zero when no invalid row lies in `initial_box`.
    pub trimming_passes: usize,
    /// The volume of `candidate_box`.
    pub final_measure: f64,
    /// The box measure that selected `candidate_box`: the built-in or the custom measure.
    pub selected_measure: f64,
    /// The options that the trim used.
    pub options: BoxSsoOptions,
}

/// A stored trim with the configuration that produced it, as the worker returns it.
#[derive(Debug, Clone)]
pub struct StoredTrimResult {
    /// The stamp of the inputs that produced the trim.
    pub producing_configuration: ConfigurationStamp,
    /// The trimmed box and its evidence.
    pub result: XRayStoredBoxResult,
}

/// Custom strategies of a stored-observation trim. A missing entry selects the built-in strategy.
///
/// The callbacks are the `BoxSsoCallbacks` hooks of the model workflow that a trim of stored rows uses. They
/// stay outside [`BoxSsoOptions`], so the options stay serializable.
#[derive(Default)]
pub struct StoredTrimCallbacks<'a> {
    /// Box measure: a box and its valid-row fraction in `[0, 1]` give a finite nonnegative value.
    /// Default: the box volume, weighted by an available fraction (`box_measure_volume`).
    pub measure: Option<&'a BoxMeasure<'a>>,
    /// Exclusion order: the scores of the invalid trim rows give complete local permutations of those rows.
    /// Default: `trimming_order` with `BoxSsoOptions::trimming_order`.
    pub ordering: Option<&'a mut dyn BoxOrdering>,
    /// Trimmer: the trim rows, their valid flags, the orders, the initial box, the trim options, and the measure
    /// (custom or built-in) give a box inside the initial box. Default: the greedy trim of `designopt_sso`.
    pub trimmer: Option<&'a mut dyn BoxTrimmer>,
}

/// Run [`trim_stored_box`] with the options of the configuration, and keep its producing configuration.
///
/// [`XRaySession::commit_stored_trim`](crate::XRaySession::commit_stored_trim) installs the box only when this
/// configuration still matches. `control` is the job clock. It is checked before the trim, between its stages
/// (labels, the initial box, the row order), at the start of every trimming pass, and after the trim. One pass
/// cannot be interrupted.
///
/// # Errors
///
/// The errors of [`trim_stored_box`], and [`XRayError::Cancelled`] or [`XRayError::DeadlineExceeded`] at the
/// next check. A trim that ends after the deadline returns `DeadlineExceeded`, not a box.
pub fn compute_stored_trim(
    domain: &XRayDomain,
    seed: u64,
    control: &JobControl,
) -> Result<StoredTrimResult> {
    compute_stored_trim_with(domain, seed, control, &mut StoredTrimCallbacks::default())
}

/// Run [`compute_stored_trim`] with custom strategies (see [`StoredTrimCallbacks`] and [`trim_stored_box_with`]).
///
/// `seed` drives a random row order. No model or sampler runs. The job clock is checked as in
/// [`compute_stored_trim`], between the stages and after the trim. With a custom measure or a custom trimmer,
/// the trimming passes run without a check, so a cancellation or a passed deadline stops the trim only after
/// its last pass. Only the built-in measure path stops at the start of a pass.
///
/// # Errors
///
/// The errors of [`trim_stored_box_with`], [`XRayError::Cancelled`], and [`XRayError::DeadlineExceeded`].
pub fn compute_stored_trim_with(
    domain: &XRayDomain,
    seed: u64,
    control: &JobControl,
    callbacks: &mut StoredTrimCallbacks<'_>,
) -> Result<StoredTrimResult> {
    let producing_configuration = domain.stamp_checked(control)?;
    let result = trim_stored_box_with_checks(domain, None, seed, &|| control.check(), callbacks)?;
    control.check()?;
    Ok(StoredTrimResult {
        producing_configuration,
        result,
    })
}

/// Shrink the extent of the valid stored rows with the box trimmer of `designopt_sso`.
///
/// The valid rows inside the design space give the initial box, and the trim removes the invalid rows inside
/// it. Valid means good and physically feasible, whatever the requirement space; a rejected row is never valid.
/// `options` selects the trimming settings; `None` uses
/// [`XRayConfig::effective_optimization_options`]. The options affect trimming only, not sampling or growth.
/// `seed` drives a random row order. No model or sampler runs.
///
/// # Errors
///
/// `InvalidInput` for an invalid configuration or options, a domain without stored observations, or no valid
/// stored row inside the design space; and the errors of the trimmer.
pub fn trim_stored_box(
    domain: &XRayDomain,
    options: Option<&BoxSsoOptions>,
    seed: u64,
) -> Result<XRayStoredBoxResult> {
    trim_stored_box_with(domain, options, seed, &mut StoredTrimCallbacks::default())
}

/// Run [`trim_stored_box`] with a custom box measure, exclusion order, or trimmer. No model or sampler runs.
///
/// A missing callback selects the built-in strategy, so empty callbacks give the result of [`trim_stored_box`].
/// The valid rows inside the design space give the initial box, and the rows inside it are the trim rows.
/// Without an invalid trim row, the box stays the initial box, and the selected measure is
/// `measure(&initial_box, Some(1.0))` for a custom measure, or the built-in result. Otherwise the orders come
/// from `trimming_order_with` with the custom ordering, and the trim from the custom trimmer (which receives the
/// custom or the built-in measure), from `trim_box_with_measure` for a custom measure, or from the built-in trim.
///
/// # Errors
///
/// - `InvalidInput` before any trim work when a custom measure without a custom trimmer meets
///   `options.trimming.workers` above one, because a custom measure runs on the calling thread.
/// - After a custom trimmer, in this order: `capped trimmer must report passes_completed within the pass cap`,
///   `stored trimmer candidate must be contained within the valid-row extent`, and
///   `stored trimmer measure must be finite and nonnegative`. A custom measure value is checked with the last
///   rule.
/// - The errors of [`trim_stored_box`] and of the callbacks.
pub fn trim_stored_box_with(
    domain: &XRayDomain,
    options: Option<&BoxSsoOptions>,
    seed: u64,
    callbacks: &mut StoredTrimCallbacks<'_>,
) -> Result<XRayStoredBoxResult> {
    trim_stored_box_with_checks(domain, options, seed, &|| Ok(()), callbacks)
}

/// The built-in measure of a stored trim: the box volume, weighted by an available valid-row fraction.
fn builtin_measure(bounds: &DesignBox, fraction: Option<f64>) -> designopt_core::Result<f64> {
    box_measure_volume(bounds, fraction.unwrap_or(1.0))
}

/// Run `trim_stored_box_with` and call `check` between its stages and, on the built-in measure path, at the start
/// of every trimming pass (`trim_box_until`). An error of `check` stops the trim and is returned unchanged. Without
/// an error, the result equals that of `trim_stored_box_with`. With several trimming workers, the
/// passes call `check` on their threads, so it must be `Sync`.
fn trim_stored_box_with_checks(
    domain: &XRayDomain,
    options: Option<&BoxSsoOptions>,
    seed: u64,
    check: &(dyn Fn() -> Result<()> + Sync),
    callbacks: &mut StoredTrimCallbacks<'_>,
) -> Result<XRayStoredBoxResult> {
    let config = domain.config();
    config.validate()?;
    let options = options
        .cloned()
        .unwrap_or_else(|| config.effective_optimization_options());
    options.validate()?;
    if callbacks.measure.is_some()
        && callbacks.trimmer.is_none()
        && !options.trimming.workers.is_serial()
    {
        return Err(invalid(
            "stored trimming with more than one worker needs the built-in measure, because a custom measure runs on the calling thread",
        ));
    }
    let data = config
        .sample_data
        .as_ref()
        .ok_or_else(|| invalid("stored trimming requires sample_data"))?;
    check()?;
    // `validate` scanned the stored values, so the deficits are built without a second scan.
    let deficits = stored_deficits(data, config)?;
    let effective = effective_evaluation(&deficits, config)?;
    let labels = label_evaluation_with_policy(
        &effective,
        options.requirement_space,
        &options.performance_scoring,
        options
            .performance_weights
            .as_ref()
            .map(|weights| weights.view()),
    )?;
    check()?;
    let inside_domain = config
        .design_space()?
        .contains(data.columns.design_samples.view())?;
    // A rejected row has a deficit of positive infinity, so it is never good or physically feasible.
    let valid: Array1<bool> = Array1::from_iter(
        (0..data.number_rows())
            .map(|row| labels.is_good_performance[row] && labels.is_physically_feasible[row]),
    );
    let admitted: Vec<usize> = (0..data.number_rows())
        .filter(|row| valid[*row] && inside_domain[*row])
        .collect();
    if admitted.is_empty() {
        return Err(invalid(
            "no stored row in the design space is valid under the current limits",
        ));
    }
    let lower = Array1::from_iter((0..data.columns.design_samples.ncols()).map(|column| {
        admitted
            .iter()
            .map(|row| data.columns.design_samples[(*row, column)])
            .fold(f64::INFINITY, f64::min)
    }));
    let upper = Array1::from_iter((0..data.columns.design_samples.ncols()).map(|column| {
        admitted
            .iter()
            .map(|row| data.columns.design_samples[(*row, column)])
            .fold(f64::NEG_INFINITY, f64::max)
    }));
    let initial_box = DesignBox::new(lower, upper)?;
    let inside = initial_box.contains(data.columns.design_samples.view())?;
    let rows: Vec<usize> = (0..data.number_rows()).filter(|row| inside[*row]).collect();
    let samples = data.columns.design_samples.select(Axis(0), &rows);
    let viable = valid.select(Axis(0), &rows);
    let scores = labels.score.select(Axis(0), &rows);
    check()?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    // A row order has no entries without a rejected row. The trimmer then keeps the box and reports zero passes.
    let orders = trimming_order_with(
        viable.mapv(|value| !value).view(),
        scores.view(),
        options.trimming_order,
        &mut rng,
        callbacks
            .ordering
            .as_mut()
            .map(|ordering| &mut **ordering as &mut dyn BoxOrdering),
    )?;
    check()?;
    let custom = callbacks.measure.is_some() || callbacks.trimmer.is_some();
    let builtin: &BoxMeasure<'_> = &builtin_measure;
    let measure: &BoxMeasure<'_> = callbacks.measure.unwrap_or(builtin);
    // `None`: no invalid trim row, so a custom strategy has nothing to trim.
    let trimmed = if custom && viable.iter().all(|valid| *valid) {
        None
    } else if let Some(trimmer) = callbacks.trimmer.as_mut() {
        let raw = trimmer.trim(
            samples.view(),
            viable.view(),
            &orders,
            &initial_box,
            &options.trimming,
            measure,
        )?;
        if options
            .trimming
            .maximum_passes
            .is_some_and(|cap| raw.passes_completed > cap)
        {
            return Err(invalid(
                "capped trimmer must report passes_completed within the pass cap",
            ));
        }
        Some(raw)
    } else if callbacks.measure.is_some() {
        Some(trim_box_with_measure(
            samples.view(),
            viable.view(),
            &orders,
            &initial_box,
            &options.trimming,
            measure,
        )?)
    } else {
        let stopped = trim_box_until(
            samples.view(),
            viable.view(),
            &orders,
            &initial_box,
            &options.trimming,
            &|| check().is_err(),
        )?;
        // The trimmer stops only when `check` failed. A cancellation or a passed deadline stays in
        // effect, so the next call returns the same error.
        let Some(result) = stopped else {
            check()?;
            return Err(XRayError::Worker(
                "the stored trim stopped although its check passed".into(),
            ));
        };
        Some(result)
    };
    let (candidate_box, selected_measure, trimming_passes, trimming_complete) = match trimmed {
        Some(result) => (
            result.candidate_box,
            result.measure,
            result.passes_completed,
            result.search_complete,
        ),
        None => (
            initial_box.clone(),
            measure(&initial_box, Some(1.0))?,
            0,
            true,
        ),
    };
    if custom {
        let candidate = &candidate_box;
        if candidate.dimension() != initial_box.dimension()
            || candidate
                .lower()
                .iter()
                .zip(initial_box.lower())
                .any(|(a, b)| a < b)
            || candidate
                .upper()
                .iter()
                .zip(initial_box.upper())
                .any(|(a, b)| a > b)
        {
            return Err(invalid(
                "stored trimmer candidate must be contained within the valid-row extent",
            ));
        }
        if !selected_measure.is_finite() || selected_measure < 0.0 {
            return Err(invalid(
                "stored trimmer measure must be finite and nonnegative",
            ));
        }
    }
    let final_inside = candidate_box.contains(data.columns.design_samples.view())?;
    Ok(XRayStoredBoxResult {
        final_measure: box_measure_volume(&candidate_box, 1.0)?,
        selected_measure,
        candidate_box,
        initial_box,
        number_stored_rows: data.number_rows(),
        total_valid_rows: admitted.len(),
        number_valid_rows: (0..data.number_rows())
            .filter(|row| final_inside[*row] && valid[*row])
            .count(),
        number_other_rows: (0..data.number_rows())
            .filter(|row| final_inside[*row] && !valid[*row])
            .count(),
        trimming_complete,
        trimming_passes,
        options,
    })
}

/// Validate optional or required column names for one declared width.
fn column_names(names: &[String], width: usize, required: bool) -> Result<()> {
    if names.is_empty() && !required {
        return Ok(());
    }
    let unique: BTreeSet<&str> = names.iter().map(String::as_str).collect();
    if names.len() != width
        || unique.len() != width
        || names.iter().any(|name| name.trim().is_empty())
    {
        return Err(invalid(
            "stored column names must contain one unique nonblank name per column",
        ));
    }
    Ok(())
}

/// Create an input error without changing stored observation evidence.
fn invalid(message: &str) -> XRayError {
    XRayError::InvalidInput(message.into())
}
