//! Inspect named observations without drawing samples or evaluating a model.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::evaluator::{convert, effective_evaluation};
use crate::projection::marked_requirement;
use crate::{
    ConfigurationStamp, DesignVariable, EvaluatorMetadata, JobControl, ObservationDigest,
    Projection, ProjectionResult, QuantityOfInterest, Result, SamplingDiagnostics, XRayConfig,
    XRayDomain, XRayError, XRayEvaluation,
};
use designopt_core::{DesignBox, DesignEvaluation};
use designopt_sso::{
    BoxSsoOptions, box_measure_volume, label_evaluation, label_evaluation_with_policy, trim_box,
    trimming_order,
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

/// Owned design rows and direct measures. Names preserve column meaning after record reordering.
/// Coordinates are finite. Measures may be infinite, but never NaN. Unsampled designs remain untested.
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
    /// Copy nonempty finite design rows and their aligned direct measures.
    /// Performance needs at least one column. None or zero physical columns means no physical requirements.
    /// Names are unique nonblank text or empty for binding to the first domain's record order.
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
    /// Equal digests identify equal observations (see `ObservationDigest` for the collision bound).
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

    /// Check matrix domains, row alignment, and optional unique names without changing any observation.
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

    /// Copy the same observations into an exact named variable and performance order.
    /// Initially unnamed columns bind in their existing order. Missing, repeated, or unknown names fail.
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
/// The first entry is black. `XRayDomain::from_stored_data` assigns these colors to quantities in order, and repeats them.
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

/// Optional overrides for `XRayDomain::from_stored_data`. `Default` selects every default.
///
/// - `design_space`: finite outer box. Default: each observed range, extended by 2 percent of the range at each end.
/// - `solution_box`: selected box. Default: the design space.
/// - `quantity_lower`, `quantity_upper`: one inclusive measure limit per quantity.
///   Default: negative and positive infinity, which means no requirement.
/// - `quantity_colors`: one violation color per quantity. Default: `OKABE_ITO`, repeated.
/// - `desired_pairs`: projection pairs. Default: all unordered pairs of variables.
#[derive(Debug, Clone, Default)]
pub struct StoredDataOptions {
    pub design_space: Option<DesignBox>,
    pub solution_box: Option<DesignBox>,
    pub quantity_lower: Option<Vec<f64>>,
    pub quantity_upper: Option<Vec<f64>>,
    pub quantity_colors: Option<Vec<[u8; 3]>>,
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
    /// Input: validated `XRaySampleData` and `StoredDataOptions`.
    /// Output: a domain with no model. Missing column names become `x1`, `x2`, ... and `q1`, `q2`, ....
    /// The design space, solution box, limits, colors, and pairs follow the defaults of `StoredDataOptions`.
    /// Theory: the default bounds make the end points of the data visible. They do not establish
    /// behavior between observed designs. A column whose width is not finite after clipping is rejected,
    /// because X-Ray needs a finite design width.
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

/// Return source rows inside the design space and the hidden coordinates of the selected solution box.
/// Displayed coordinates span the design space. Row order and duplicate observations remain unchanged.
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

/// Convert direct stored measures using the current declared inclusive limits and unit conversion weights.
/// Return aligned deficits and raw measures. Positive infinity retains explicit response rejection. No model runs.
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

/// Convert the stored measures of `data` to deficits with the limits and weights of `config`.
/// Input: observations that passed `XRaySampleData::validate_for_config` for `config`.
/// Output: one deficit row per stored row. The raw measures are borrowed, not copied.
/// Positive infinity keeps an explicit response rejection.
pub(crate) fn stored_deficits(
    data: &XRaySampleData,
    config: &XRayConfig,
) -> Result<DesignEvaluation> {
    Ok(DesignEvaluation::new(
        convert(data.columns.performance_measures.view(), &config.quantities)?,
        convert(
            data.columns.physical_measures.view(),
            &config.physical_quantities,
        )?,
    )?)
}

/// Classify stored observations once, then retain each panel's eligible rows and original source indices.
/// Return zero evaluator and sampler work. Empty panels are valid. Cancellation returns no partial result.
/// The seed controls only random violation markers; it never generates a design or a response.
/// The row lists of the work plan are the panel rows, so each pair selects its rows once per request.
/// The stored values are scanned once by `XRayConfig::validate`. The later steps read the
/// validated observations directly and copy no raw measure that the result does not keep.
/// Panels with the same eligible rows share one set of arrays (see `Projection`), so each
/// distinct row list is copied once. The values of every panel are those of a separate copy.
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
    let deficits = stored_deficits(data, config)?;
    let effective = effective_evaluation(&deficits, config)?;
    let labels = label_evaluation(&effective, config.requirement_space)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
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
                config.marker_criterion,
                &mut rng,
            )
        })
        .collect();
    let pairs = config.projection_pairs();
    let mut projections: Vec<Projection> = Vec::with_capacity(pairs.len());
    // Panels with the same eligible rows hold the same values, so they share one set of arrays.
    // With the default box equal to the design space, every row is eligible in every panel,
    // and all panels share one copy of the observations instead of one copy per pair.
    let mut first_panel_of_rows: HashMap<Arc<Vec<usize>>, usize> = HashMap::new();
    for (panel, (&pair, rows)) in pairs.iter().zip(pair_rows).enumerate() {
        control.check()?;
        if let Some(&earlier) = first_panel_of_rows.get(&rows) {
            let mut shared = projections[earlier].clone();
            shared.pair = pair;
            projections.push(shared);
            control.advance(0, 1, 0)?;
            continue;
        }
        let rows = Arc::new(rows);
        let select_flags =
            |flags: &[bool]| Arc::new(rows.iter().map(|index| flags[*index]).collect());
        projections.push(Projection {
            pair,
            samples: Arc::new(select_rows(data.columns.design_samples.view(), &rows)),
            performance_deficit: Arc::new(select_rows(
                deficits.performance_deficit().view(),
                &rows,
            )),
            physical_deficit: Arc::new(select_rows(
                deficits.physical_feasibility_deficit().view(),
                &rows,
            )),
            performance_active: config
                .quantities
                .iter()
                .map(|quantity| quantity.active)
                .collect(),
            numeric_channels: Default::default(),
            chunk_lengths: vec![],
            batch_metadata: Default::default(),
            performance_measure: config
                .retain_raw_measures
                .then(|| Arc::new(select_rows(data.columns.performance_measures.view(), &rows))),
            physical_measure: config
                .retain_raw_measures
                .then(|| Arc::new(select_rows(data.columns.physical_measures.view(), &rows))),
            score: Arc::new(rows.iter().map(|index| labels.score[*index]).collect()),
            is_good_performance: Arc::new(
                rows.iter()
                    .map(|index| labels.is_good_performance[*index])
                    .collect(),
            ),
            is_physically_feasible: Arc::new(
                rows.iter()
                    .map(|index| labels.is_physically_feasible[*index])
                    .collect(),
            ),
            is_acceptable: Arc::new(
                rows.iter()
                    .map(|index| labels.is_acceptable[*index])
                    .collect(),
            ),
            is_useful: Arc::new(rows.iter().map(|index| labels.is_useful[*index]).collect()),
            model_rejected: select_flags(&rejected),
            violated_requirement: Arc::new(rows.iter().map(|index| violated[*index]).collect()),
            source_indices: Some(Arc::clone(&rows)),
        });
        first_panel_of_rows.insert(rows, panel);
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
    })
}

/// A box chosen only from observed rows. Its interior does not certify unobserved designs.
#[derive(Debug, Clone, Serialize)]
pub struct XRayStoredBoxResult {
    pub candidate_box: DesignBox,
    pub initial_box: DesignBox,
    pub number_stored_rows: usize,
    pub total_valid_rows: usize,
    pub number_valid_rows: usize,
    pub number_other_rows: usize,
    pub trimming_complete: bool,
    pub trimming_passes: usize,
    pub final_measure: f64,
    pub selected_measure: f64,
    pub options: BoxSsoOptions,
}

/// A stored trim with the configuration that produced it, as the worker returns it.
#[derive(Debug, Clone)]
pub struct StoredTrimResult {
    pub producing_configuration: ConfigurationStamp,
    pub result: XRayStoredBoxResult,
}

/// Run `trim_stored_box` with the options of the configuration, and keep its producing configuration.
/// `XRaySession::commit_stored_trim` installs the box only when this configuration still matches.
///
/// `control` is the job clock. It is checked before the trim, between its stages (labels, the
/// initial box, the row order, the trimmer), and after it. A cancelled or expired job therefore
/// stops at the next stage and returns `XRayError::Cancelled` or `XRayError::DeadlineExceeded`.
/// A trim that ends after the deadline returns `DeadlineExceeded`, not a box. One trimmer stage
/// cannot be interrupted: the native trimmer of `designopt-sso` has no stop check inside its passes.
pub fn compute_stored_trim(
    domain: &XRayDomain,
    seed: u64,
    control: &JobControl,
) -> Result<StoredTrimResult> {
    let producing_configuration = domain.stamp_checked(control)?;
    let result = trim_stored_box_with_checks(domain, None, seed, &|| control.check())?;
    control.check()?;
    Ok(StoredTrimResult {
        producing_configuration,
        result,
    })
}

/// Shrink the extent of valid observed rows with the existing native box trimmer.
/// `options` selects the trimming settings. `None` uses `XRayConfig::effective_optimization_options`:
/// the configured options when they exist, otherwise reduced passes with a 200-pass cap.
/// Options affect trimming only, not sampling or growth.
/// Valid means good performance and physical feasibility with no rejected response, regardless of the intermediate
/// requirement space. Return contained geometry, actual row counts, and search-completeness evidence.
/// No model or sampler runs.
pub fn trim_stored_box(
    domain: &XRayDomain,
    options: Option<&BoxSsoOptions>,
    seed: u64,
) -> Result<XRayStoredBoxResult> {
    trim_stored_box_with_checks(domain, options, seed, &|| Ok(()))
}

/// Run `trim_stored_box` and call `check` between its stages. An error of `check` stops the trim
/// and is returned unchanged. Without an error, the result equals that of `trim_stored_box`.
fn trim_stored_box_with_checks(
    domain: &XRayDomain,
    options: Option<&BoxSsoOptions>,
    seed: u64,
    check: &dyn Fn() -> Result<()>,
) -> Result<XRayStoredBoxResult> {
    let config = domain.config();
    config.validate()?;
    let options = options
        .cloned()
        .unwrap_or_else(|| config.effective_optimization_options());
    options.validate()?;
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
    let orders = trimming_order(
        viable.mapv(|value| !value).view(),
        scores.view(),
        options.trimming_order,
        &mut rng,
    )?;
    check()?;
    let result = trim_box(
        samples.view(),
        viable.view(),
        &orders,
        &initial_box,
        &options.trimming,
    )?;
    let final_inside = result
        .candidate_box
        .contains(data.columns.design_samples.view())?;
    Ok(XRayStoredBoxResult {
        final_measure: box_measure_volume(&result.candidate_box, 1.0)?,
        selected_measure: result.measure,
        candidate_box: result.candidate_box,
        initial_box,
        number_stored_rows: data.number_rows(),
        total_valid_rows: admitted.len(),
        number_valid_rows: (0..data.number_rows())
            .filter(|row| final_inside[*row] && valid[*row])
            .count(),
        number_other_rows: (0..data.number_rows())
            .filter(|row| final_inside[*row] && !valid[*row])
            .count(),
        trimming_complete: result.search_complete,
        trimming_passes: result.passes_completed,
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
