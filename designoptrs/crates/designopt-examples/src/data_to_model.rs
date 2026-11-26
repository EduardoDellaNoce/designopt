//! Records and the reference relation of the data-to-model lesson `data_to_model_to_solution_space`.
//!
//! Behavior: [`LinearModelRecord`] stores a fitted linear model as numbers and text: the intercept flag, the column
//! names, the coefficient array (the intercept row first when present, then one row per design variable; one column
//! per measure), the training arrays, and the retained and excluded data rows. [`LinearModelRecord::predict`] rebuilds
//! the model predictions `[1, x] @ coefficients` (or `x @ coefficients`) without the model type.
//! [`XRayProblemRecord`] stores an X-Ray problem: the design variables, the quantities of interest, the parameters,
//! the plot pairs, the design space, and the performance limits. Both records write and read the JSON layouts that
//! DesignOptPy writes for the same lesson (`model_record.json` and `problem_record.json`), so each implementation reads
//! the records of the other. [`reference_relation`] is the affine system behind the packaged noisy linear data.
//!
//! Theory: a record holds numbers and text only, so a later session can rebuild the predictions or the problem without
//! the model type, the fit, or the workbook. JSON has no infinity and no NaN, so a nonfinite number is written as the
//! tag `{"state": "nonfinite", "value": "positive_infinity" | "negative_infinity" | "nan"}`. A real quantity is a JSON
//! float, also when it is whole, and a count or an index is a JSON integer, so equal records give equal JSON values in
//! both implementations. Key order is not part of a layout: a reader looks up every key by name, and the
//! `serde_json::Value` objects of this module sort their keys. A reader rejects a missing or an unknown key and every
//! inconsistent content with an input error that names the key, so a damaged record never rebuilds a wrong model.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_io::model_data::WorkbookModelData;
use designopt_surrogate::{LinearSurrogate, SurrogateModel};
use designopt_xray::{DesignParameter, DesignVariable, QuantityOfInterest, XRayConfig, XRayError};
use ndarray::{Array2, ArrayView2};
use serde_json::{Map, Number, Value};

/// Identity of the fitted-model evaluator that the lesson registers for the X-Ray workbook.
pub const SURROGATE_EVALUATOR_ID: &str = "examples.noisy_linear_surrogate";

/// Contract version of the fitted-model evaluator: three design columns in, the measure columns of the data out.
pub const SURROGATE_EVALUATOR_VERSION: &str = "1";

/// File name of the model record in a saved run folder.
pub const MODEL_RECORD_FILE: &str = "model_record.json";

/// File name of the problem record in a saved run folder.
pub const PROBLEM_RECORD_FILE: &str = "problem_record.json";

/// Text keys of every variable, quantity, and parameter entry of the problem record.
const ENTRY_TEXT_KEYS: [&str; 4] = ["name", "display_name", "description", "unit"];

/// Return the affine reference relation behind the packaged noisy linear data.
///
/// Input: designs `[x1, x2, x3]`, one design per row, any number of rows. Output: one row per design with
/// `y1_ref = 100 + x1 + 2 x2 + 3 x3` and `y2_ref = 200 + 4 x1 + 5 x2 + 6 x3`. Nonfinite designs give nonfinite rows.
/// Errors: an input error for a matrix without exactly three columns.
///
/// Every row of the packaged data lies within 4.90 of `y1_ref` and within 9.85 of `y2_ref`, so the data behave as this
/// relation plus bounded noise. The relation is known only for the packaged data.
pub fn reference_relation(designs: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    if designs.ncols() != 3 {
        return Err(invalid(
            "designs must be a sample-major matrix with three columns",
        ));
    }
    Ok(Array2::from_shape_fn(
        (designs.nrows(), 2),
        |(row, column)| {
            let (x1, x2, x3) = (designs[(row, 0)], designs[(row, 1)], designs[(row, 2)]);
            if column == 0 {
                100.0 + x1 + 2.0 * x2 + 3.0 * x3
            } else {
                200.0 + 4.0 * x1 + 5.0 * x2 + 6.0 * x3
            }
        },
    ))
}

/// A fitted linear model as numbers and text, so it predicts without the model type.
///
/// The fields are public, so a caller can build a record by hand; [`LinearModelRecord::predict`] and
/// [`LinearModelRecord::to_json`] check the coefficient shape again. DesignOptPy has the same record and layout.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearModelRecord {
    /// Whether the first coefficient row is a constant term.
    pub include_intercept: bool,
    /// Names of the `D` design columns.
    pub design_variable_names: Vec<String>,
    /// Names of the `M` measure columns.
    pub measure_names: Vec<String>,
    /// Coefficients, shape `(D + include_intercept, M)`: the intercept row first when present, then one row per
    /// design variable.
    pub coefficients: Array2<f64>,
    /// Designs of the fit, shape `(N, D)`, one row per retained data row.
    pub training_design_samples: Array2<f64>,
    /// Measures of the fit, shape `(N, M)`, aligned with the designs.
    pub training_measures: Array2<f64>,
    /// Ascending zero-based data rows used in the fit; `N` entries.
    pub retained_rows: Vec<usize>,
    /// Ascending zero-based data rows with a NaN or infinite value. With `retained_rows`, every data row once.
    pub excluded_rows: Vec<usize>,
}

impl LinearModelRecord {
    /// Return the record of a linear model fitted to the complete rows of a data set.
    ///
    /// Inputs: a fitted `LinearSurrogate` and the data set whose complete rows it was fitted to. Output: the record
    /// with the coefficients and the training arrays of the model, the column names of the data, the retained rows
    /// `data.complete_rows()` (the rows finite in every design and measure column), and the other rows as excluded.
    ///
    /// Errors (input errors): the model is not fitted; its training row count differs from the number of complete
    /// rows (a model fitted to other rows); or its coefficient shape is not `(D + include_intercept, M)` for the data
    /// columns. The training rows of the model are not compared value by value.
    pub fn from_linear_surrogate(
        model: &LinearSurrogate,
        data: &WorkbookModelData,
    ) -> Result<Self> {
        let (Some(coefficients), Some(training)) = (model.coefficients(), model.training_data())
        else {
            return Err(invalid("the model is not fitted"));
        };
        let retained_rows = data.complete_rows();
        if training.samples.nrows() != retained_rows.len() {
            return Err(invalid(
                "the model training row count differs from the retained row count",
            ));
        }
        let include_intercept = model.options.include_intercept;
        let expected = (
            data.design_variable_names.len() + usize::from(include_intercept),
            data.measure_names.len(),
        );
        if coefficients.dim() != expected {
            return Err(invalid(
                "the model coefficients do not fit the data columns",
            ));
        }
        let excluded_rows = (0..data.design_samples.nrows())
            .filter(|row| retained_rows.binary_search(row).is_err())
            .collect();
        Ok(Self {
            include_intercept,
            design_variable_names: data.design_variable_names.clone(),
            measure_names: data.measure_names.clone(),
            coefficients: coefficients.clone(),
            training_design_samples: training.samples.clone(),
            training_measures: training.measures.clone(),
            retained_rows,
            excluded_rows,
        })
    }

    /// Return the model predictions of designs from the stored coefficients.
    ///
    /// Input: finite designs with `D` columns, one design per row. Output: shape `(n, M)`,
    /// `c0 + x1 c1 + ... + xD cD` with an intercept, else `x1 c1 + ... + xD cD`, column by column.
    /// Errors (input errors): a column count other than `D`, a nonfinite design, or a coefficient array whose row
    /// count is not `D + include_intercept`.
    pub fn predict(&self, designs: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let width = self.design_variable_names.len();
        let offset = usize::from(self.include_intercept);
        if self.coefficients.nrows() != width + offset {
            return Err(invalid("coefficients must have one row per term"));
        }
        if designs.ncols() != width {
            return Err(invalid(format!("design samples must have {width} columns")));
        }
        if designs.iter().any(|value| !value.is_finite()) {
            return Err(invalid("design samples must be finite"));
        }
        let coefficients = &self.coefficients;
        Ok(Array2::from_shape_fn(
            (designs.nrows(), coefficients.ncols()),
            |(row, column)| {
                let constant = if self.include_intercept {
                    coefficients[(0, column)]
                } else {
                    0.0
                };
                (0..width).fold(constant, |sum, variable| {
                    sum + designs[(row, variable)] * coefficients[(variable + offset, column)]
                })
            },
        ))
    }

    /// Return the record in the shared `model_record.json` layout.
    ///
    /// Output: an object with `record` (`"linear-model"`), `version` (1), `include_intercept`,
    /// `design_variable_names`, `measure_names`, `coefficients`, `training_design_samples`, `training_measures`
    /// (lists of rows of JSON floats or nonfinite tags), `retained_rows`, and `excluded_rows` (JSON integers).
    pub fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert("record".into(), Value::from("linear-model"));
        object.insert("version".into(), Value::from(1_u64));
        object.insert(
            "include_intercept".into(),
            Value::from(self.include_intercept),
        );
        object.insert(
            "design_variable_names".into(),
            Value::from(self.design_variable_names.clone()),
        );
        object.insert(
            "measure_names".into(),
            Value::from(self.measure_names.clone()),
        );
        object.insert("coefficients".into(), json_matrix(&self.coefficients));
        object.insert(
            "training_design_samples".into(),
            json_matrix(&self.training_design_samples),
        );
        object.insert(
            "training_measures".into(),
            json_matrix(&self.training_measures),
        );
        object.insert(
            "retained_rows".into(),
            Value::from(self.retained_rows.clone()),
        );
        object.insert(
            "excluded_rows".into(),
            Value::from(self.excluded_rows.clone()),
        );
        Value::Object(object)
    }

    /// Return the record of a `model_record.json` value, after checking every key.
    ///
    /// Input: a JSON value in the layout of [`LinearModelRecord::to_json`], for example a file of either
    /// implementation. Output: the record.
    /// Errors (input errors that name the key): a value that is not an object; a missing or an unknown key; `record`
    /// other than `"linear-model"` or `version` other than 1; a value of the wrong kind; coefficients without one row
    /// per term (`D + include_intercept`) and one column per measure; training arrays with the wrong widths or
    /// unaligned rows; a nonfinite coefficient or training value; `retained_rows` without one index per training row;
    /// row lists that are not strictly ascending; and retained and excluded rows that do not together hold every
    /// index of `[0, N)` once.
    pub fn from_json(value: &Value) -> Result<Self> {
        let object = read_keys(
            value,
            &[
                "record",
                "version",
                "include_intercept",
                "design_variable_names",
                "measure_names",
                "coefficients",
                "training_design_samples",
                "training_measures",
                "retained_rows",
                "excluded_rows",
            ],
            "model record",
        )?;
        read_header(object, "linear-model")?;
        let include_intercept = read_flag(&object["include_intercept"], "include_intercept")?;
        let variables = read_names(&object["design_variable_names"], "design_variable_names")?;
        let measures = read_names(&object["measure_names"], "measure_names")?;
        let coefficients = read_matrix(&object["coefficients"], "coefficients", measures.len())?;
        if coefficients.nrows() != variables.len() + usize::from(include_intercept) {
            return Err(invalid("coefficients must have one row per term"));
        }
        let designs = read_matrix(
            &object["training_design_samples"],
            "training_design_samples",
            variables.len(),
        )?;
        let training_measures = read_matrix(
            &object["training_measures"],
            "training_measures",
            measures.len(),
        )?;
        if training_measures.nrows() != designs.nrows() {
            return Err(invalid(
                "training_measures must have one row per training design",
            ));
        }
        for (key, values) in [
            ("coefficients", &coefficients),
            ("training_design_samples", &designs),
            ("training_measures", &training_measures),
        ] {
            if values.iter().any(|value| !value.is_finite()) {
                return Err(invalid(format!("{key} must be finite")));
            }
        }
        let indices = |key: &str| -> Result<Vec<usize>> {
            read_list(&object[key], key)?
                .iter()
                .map(|item| read_index(item, key))
                .collect()
        };
        let retained = indices("retained_rows")?;
        let excluded = indices("excluded_rows")?;
        if retained.len() != designs.nrows() {
            return Err(invalid(
                "retained_rows must hold one index per training row",
            ));
        }
        for (key, rows) in [("retained_rows", &retained), ("excluded_rows", &excluded)] {
            if rows.windows(2).any(|pair| pair[1] <= pair[0]) {
                return Err(invalid(format!("{key} must be strictly ascending")));
            }
        }
        let mut every: Vec<usize> = retained.iter().chain(&excluded).copied().collect();
        every.sort_unstable();
        if every.iter().enumerate().any(|(index, row)| index != *row) {
            return Err(invalid(
                "retained_rows and excluded_rows must partition the data rows",
            ));
        }
        Ok(Self {
            include_intercept,
            design_variable_names: variables,
            measure_names: measures,
            coefficients,
            training_design_samples: designs,
            training_measures,
            retained_rows: retained,
            excluded_rows: excluded,
        })
    }
}

/// An X-Ray problem definition as numbers and text.
///
/// Each variable and quantity holds its effective display name: the display name, or the name when the workbook cell
/// is empty, as DesignOptPy records do. `designopt_xray::DesignParameter` has no display name, so [`to_json`] writes
/// the parameter name there and [`from_json`] checks that the key is text and does not keep it: a DesignOptPy
/// parameter display name that differs from its name does not survive a Rust read and write.
///
/// [`to_json`]: XRayProblemRecord::to_json
/// [`from_json`]: XRayProblemRecord::from_json
#[derive(Debug, Clone, PartialEq)]
pub struct XRayProblemRecord {
    /// Variables in model column order, with their design and solution-box intervals.
    pub design_variables: Vec<DesignVariable>,
    /// Quantities in model output order, with limits, activity, and display settings.
    pub quantities_of_interest: Vec<QuantityOfInterest>,
    /// Constant parameters of a model evaluator, in declared order.
    pub parameters: Vec<DesignParameter>,
    /// Zero-based variable pairs of the projections.
    pub desired_pairs: Vec<[usize; 2]>,
    /// Lower design-variable bounds, one per variable.
    pub design_lower: Vec<f64>,
    /// Upper design-variable bounds, one per variable.
    pub design_upper: Vec<f64>,
    /// Lower limits of the quantities of interest; `-inf` removes the side.
    pub performance_lower: Vec<f64>,
    /// Upper limits of the quantities of interest; `+inf` removes the side.
    pub performance_upper: Vec<f64>,
}

impl XRayProblemRecord {
    /// Return the problem record of an X-Ray configuration, for example one read from a workbook.
    ///
    /// Input: a configuration. Output: its variables and performance quantities with effective display names, its
    /// parameters, its pairs, its design bounds, and its performance limits. The evaluator, the physical quantities,
    /// the sample count, and the display options are not part of the record.
    pub fn from_config(config: &XRayConfig) -> Self {
        Self {
            design_variables: config
                .variables
                .iter()
                .map(|variable| DesignVariable {
                    display_name: effective_name(&variable.display_name, &variable.name),
                    ..variable.clone()
                })
                .collect(),
            quantities_of_interest: config
                .quantities
                .iter()
                .map(|quantity| QuantityOfInterest {
                    display_name: effective_name(&quantity.display_name, &quantity.name),
                    ..quantity.clone()
                })
                .collect(),
            parameters: config.parameters.clone(),
            desired_pairs: config.desired_pairs.clone(),
            design_lower: config.variables.iter().map(|v| v.lower).collect(),
            design_upper: config.variables.iter().map(|v| v.upper).collect(),
            performance_lower: config.quantities.iter().map(|q| q.lower).collect(),
            performance_upper: config.quantities.iter().map(|q| q.upper).collect(),
        }
    }

    /// Return the record in the shared `problem_record.json` layout.
    ///
    /// Output: an object with `record` (`"xray-problem"`), `version` (1), `design_variables`,
    /// `quantities_of_interest`, `parameters` (entries with their effective display names; colors as lowercase
    /// `#rrggbb` text; empty text as `""`), `desired_pairs` (lists of two JSON integers), `design_space`, and
    /// `performance_limits` (objects with `lower` and `upper` lists of JSON floats or nonfinite tags).
    pub fn to_json(&self) -> Value {
        let text_keys = |name: &str, display_name: &str, description: &str, unit: &str| {
            let display_name = effective_name(display_name, name);
            let mut entry = Map::new();
            for (key, text) in
                ENTRY_TEXT_KEYS
                    .into_iter()
                    .zip([name, display_name.as_str(), description, unit])
            {
                entry.insert(key.into(), Value::from(text));
            }
            entry
        };
        let variables = self
            .design_variables
            .iter()
            .map(|v| {
                let mut entry = text_keys(&v.name, &v.display_name, &v.description, &v.unit);
                for (key, value) in [
                    ("lower", v.lower),
                    ("upper", v.upper),
                    ("box_lower", v.box_lower),
                    ("box_upper", v.box_upper),
                ] {
                    entry.insert(key.into(), json_number(value));
                }
                Value::Object(entry)
            })
            .collect();
        let quantities = self
            .quantities_of_interest
            .iter()
            .map(|q| {
                let mut entry = text_keys(&q.name, &q.display_name, &q.description, &q.unit);
                entry.insert("lower".into(), json_number(q.lower));
                entry.insert("upper".into(), json_number(q.upper));
                entry.insert("active".into(), Value::from(q.active));
                entry.insert(
                    "violation_text".into(),
                    Value::from(q.violation_text.as_str()),
                );
                entry.insert(
                    "violation_color".into(),
                    Value::from(color_text(q.violation_color)),
                );
                Value::Object(entry)
            })
            .collect();
        let parameters = self
            .parameters
            .iter()
            .map(|p| {
                // A native parameter has no display name, so the name stands for it.
                let mut entry = text_keys(&p.name, &p.name, &p.description, &p.unit);
                entry.insert("value".into(), json_number(p.value));
                Value::Object(entry)
            })
            .collect();
        let bounds = |lower: &[f64], upper: &[f64]| {
            let mut entry = Map::new();
            entry.insert("lower".into(), json_numbers(lower));
            entry.insert("upper".into(), json_numbers(upper));
            Value::Object(entry)
        };
        let mut object = Map::new();
        object.insert("record".into(), Value::from("xray-problem"));
        object.insert("version".into(), Value::from(1_u64));
        object.insert("design_variables".into(), Value::Array(variables));
        object.insert("quantities_of_interest".into(), Value::Array(quantities));
        object.insert("parameters".into(), Value::Array(parameters));
        object.insert(
            "desired_pairs".into(),
            Value::Array(
                self.desired_pairs
                    .iter()
                    .map(|pair| Value::from(pair.to_vec()))
                    .collect(),
            ),
        );
        object.insert(
            "design_space".into(),
            bounds(&self.design_lower, &self.design_upper),
        );
        object.insert(
            "performance_limits".into(),
            bounds(&self.performance_lower, &self.performance_upper),
        );
        Value::Object(object)
    }

    /// Return the record of a `problem_record.json` value, after checking every key.
    ///
    /// Input: a JSON value in the layout of [`XRayProblemRecord::to_json`], for example a file of either
    /// implementation. Output: the record; an empty display name becomes the name.
    /// Errors (input errors that name the key): a value that is not an object; a missing or an unknown key in the
    /// record or in an entry; `record` other than `"xray-problem"` or `version` other than 1; a value of the wrong kind;
    /// an entry that its X-Ray type rejects (`DesignVariable::validate`, `QuantityOfInterest::validate`,
    /// `DesignParameter::new`), named as `design_variables[i]` and so on; a color that is not `#rrggbb` text; a pair
    /// that does not hold two different variable indices; a design space that differs from the variable bounds; and
    /// performance limits that differ from the quantity limits.
    pub fn from_json(value: &Value) -> Result<Self> {
        let object = read_keys(
            value,
            &[
                "record",
                "version",
                "design_variables",
                "quantities_of_interest",
                "parameters",
                "desired_pairs",
                "design_space",
                "performance_limits",
            ],
            "problem record",
        )?;
        read_header(object, "xray-problem")?;
        let mut design_variables = Vec::new();
        for (index, item) in read_list(&object["design_variables"], "design_variables")?
            .iter()
            .enumerate()
        {
            let key = format!("design_variables[{index}]");
            let entry = read_keys(
                item,
                &[
                    "name",
                    "display_name",
                    "description",
                    "unit",
                    "lower",
                    "upper",
                    "box_lower",
                    "box_upper",
                ],
                &key,
            )?;
            let name = read_text(&entry["name"], &format!("{key}.name"))?;
            let variable = DesignVariable {
                display_name: effective_name(
                    &read_text(&entry["display_name"], &format!("{key}.display_name"))?,
                    &name,
                ),
                description: read_text(&entry["description"], &format!("{key}.description"))?,
                unit: read_text(&entry["unit"], &format!("{key}.unit"))?,
                lower: read_number(&entry["lower"], &format!("{key}.lower"))?,
                upper: read_number(&entry["upper"], &format!("{key}.upper"))?,
                box_lower: read_number(&entry["box_lower"], &format!("{key}.box_lower"))?,
                box_upper: read_number(&entry["box_upper"], &format!("{key}.box_upper"))?,
                name,
            };
            variable
                .validate()
                .map_err(|error| entry_error(&key, error))?;
            design_variables.push(variable);
        }
        let mut quantities_of_interest = Vec::new();
        for (index, item) in read_list(&object["quantities_of_interest"], "quantities_of_interest")?
            .iter()
            .enumerate()
        {
            let key = format!("quantities_of_interest[{index}]");
            let entry = read_keys(
                item,
                &[
                    "name",
                    "display_name",
                    "description",
                    "unit",
                    "lower",
                    "upper",
                    "active",
                    "violation_text",
                    "violation_color",
                ],
                &key,
            )?;
            let name = read_text(&entry["name"], &format!("{key}.name"))?;
            let quantity = QuantityOfInterest {
                display_name: effective_name(
                    &read_text(&entry["display_name"], &format!("{key}.display_name"))?,
                    &name,
                ),
                description: read_text(&entry["description"], &format!("{key}.description"))?,
                unit: read_text(&entry["unit"], &format!("{key}.unit"))?,
                lower: read_number(&entry["lower"], &format!("{key}.lower"))?,
                upper: read_number(&entry["upper"], &format!("{key}.upper"))?,
                active: read_flag(&entry["active"], &format!("{key}.active"))?,
                violation_color: read_color(
                    &entry["violation_color"],
                    &format!("{key}.violation_color"),
                )?,
                violation_text: read_text(
                    &entry["violation_text"],
                    &format!("{key}.violation_text"),
                )?,
                name,
            };
            quantity
                .validate()
                .map_err(|error| entry_error(&key, error))?;
            quantities_of_interest.push(quantity);
        }
        let mut parameters = Vec::new();
        for (index, item) in read_list(&object["parameters"], "parameters")?
            .iter()
            .enumerate()
        {
            let key = format!("parameters[{index}]");
            let entry = read_keys(
                item,
                &["name", "display_name", "description", "unit", "value"],
                &key,
            )?;
            // The display name must be text; a native parameter has no field to keep it.
            read_text(&entry["display_name"], &format!("{key}.display_name"))?;
            let mut parameter = DesignParameter::new(
                read_text(&entry["name"], &format!("{key}.name"))?,
                read_number(&entry["value"], &format!("{key}.value"))?,
            )
            .map_err(|error| entry_error(&key, error))?;
            parameter.description =
                read_text(&entry["description"], &format!("{key}.description"))?;
            parameter.unit = read_text(&entry["unit"], &format!("{key}.unit"))?;
            parameters.push(parameter);
        }
        let mut desired_pairs = Vec::new();
        for item in read_list(&object["desired_pairs"], "desired_pairs")? {
            let pair = read_list(item, "desired_pairs")?
                .iter()
                .map(|value| read_index(value, "desired_pairs"))
                .collect::<Result<Vec<usize>>>()?;
            match pair[..] {
                [first, second]
                    if first != second && first.max(second) < design_variables.len() =>
                {
                    desired_pairs.push([first, second]);
                }
                _ => {
                    return Err(invalid(
                        "desired_pairs must hold pairs of two different variable indices",
                    ));
                }
            }
        }
        let space = read_keys(&object["design_space"], &["lower", "upper"], "design_space")?;
        let design_lower = read_vector(
            &space["lower"],
            "design_space.lower",
            design_variables.len(),
        )?;
        let design_upper = read_vector(
            &space["upper"],
            "design_space.upper",
            design_variables.len(),
        )?;
        if !design_variables
            .iter()
            .zip(design_lower.iter().zip(&design_upper))
            .all(|(v, (lower, upper))| v.lower == *lower && v.upper == *upper)
        {
            return Err(invalid(
                "design_space must equal the design-variable bounds",
            ));
        }
        let limits = read_keys(
            &object["performance_limits"],
            &["lower", "upper"],
            "performance_limits",
        )?;
        let performance_lower = read_vector(
            &limits["lower"],
            "performance_limits.lower",
            quantities_of_interest.len(),
        )?;
        let performance_upper = read_vector(
            &limits["upper"],
            "performance_limits.upper",
            quantities_of_interest.len(),
        )?;
        if !quantities_of_interest
            .iter()
            .zip(performance_lower.iter().zip(&performance_upper))
            .all(|(q, (lower, upper))| q.lower == *lower && q.upper == *upper)
        {
            return Err(invalid(
                "performance_limits must equal the quantity-of-interest limits",
            ));
        }
        Ok(Self {
            design_variables,
            quantities_of_interest,
            parameters,
            desired_pairs,
            design_lower,
            design_upper,
            performance_lower,
            performance_upper,
        })
    }
}

/// Return an input error with `message`.
fn invalid(message: impl Into<String>) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

/// Return an input error for an entry that its X-Ray record type rejects, prefixed with the entry key.
fn entry_error(key: &str, error: XRayError) -> DesignOptError {
    let message = match error {
        XRayError::InvalidInput(message) => message,
        other => other.to_string(),
    };
    invalid(format!("{key}: {message}"))
}

/// Return the display name, or the name when the display name is empty (the effective display name).
fn effective_name(display_name: &str, name: &str) -> String {
    if display_name.is_empty() {
        name.to_owned()
    } else {
        display_name.to_owned()
    }
}

/// Return a finite number as a JSON float, or a nonfinite number as its tag
/// `{"state": "nonfinite", "value": "positive_infinity" | "negative_infinity" | "nan"}`.
fn json_number(value: f64) -> Value {
    match Number::from_f64(value) {
        Some(number) => Value::Number(number),
        None => {
            let name = if value.is_nan() {
                "nan"
            } else if value > 0.0 {
                "positive_infinity"
            } else {
                "negative_infinity"
            };
            let mut tag = Map::new();
            tag.insert("state".into(), Value::from("nonfinite"));
            tag.insert("value".into(), Value::from(name));
            Value::Object(tag)
        }
    }
}

/// Return numbers as a JSON list of floats or nonfinite tags.
fn json_numbers(values: &[f64]) -> Value {
    Value::Array(values.iter().copied().map(json_number).collect())
}

/// Return a matrix as a JSON list of rows; each row is a list of floats or nonfinite tags.
fn json_matrix(values: &Array2<f64>) -> Value {
    Value::Array(
        values
            .rows()
            .into_iter()
            .map(|row| Value::Array(row.iter().copied().map(json_number).collect()))
            .collect(),
    )
}

/// Return a color as lowercase `#rrggbb` text.
fn color_text(color: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", color[0], color[1], color[2])
}

/// Check that `value` is a JSON object with exactly the keys `keys`, and return it.
/// Errors: "`record` must be a JSON object", "`record` has no key 'k'", or "`record` has the unknown key 'k'"
/// (the first unknown key in sorted order).
fn read_keys<'a>(value: &'a Value, keys: &[&str], record: &str) -> Result<&'a Map<String, Value>> {
    let object = value
        .as_object()
        .ok_or_else(|| invalid(format!("{record} must be a JSON object")))?;
    if let Some(missing) = keys.iter().find(|key| !object.contains_key(**key)) {
        return Err(invalid(format!("{record} has no key '{missing}'")));
    }
    if let Some(unknown) = object.keys().find(|key| !keys.contains(&key.as_str())) {
        return Err(invalid(format!("{record} has the unknown key '{unknown}'")));
    }
    Ok(object)
}

/// Check the `record` text and the `version` number of a record object.
/// Errors: "record must be '`record`'" or "version must be 1".
fn read_header(object: &Map<String, Value>, record: &str) -> Result<()> {
    if object.get("record").and_then(Value::as_str) != Some(record) {
        return Err(invalid(format!("record must be '{record}'")));
    }
    if object.get("version").and_then(Value::as_f64) != Some(1.0) {
        return Err(invalid("version must be 1"));
    }
    Ok(())
}

/// Return a JSON list, or an input error "`key` must be a JSON list".
fn read_list<'a>(value: &'a Value, key: &str) -> Result<&'a Vec<Value>> {
    value
        .as_array()
        .ok_or_else(|| invalid(format!("{key} must be a JSON list")))
}

/// Return JSON text, or an input error "`key` must be text".
fn read_text(value: &Value, key: &str) -> Result<String> {
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| invalid(format!("{key} must be text")))
}

/// Return a JSON Boolean, or an input error "`key` must be true or false".
fn read_flag(value: &Value, key: &str) -> Result<bool> {
    value
        .as_bool()
        .ok_or_else(|| invalid(format!("{key} must be true or false")))
}

/// Return a JSON number (not a Boolean) or a nonfinite tag as `f64`.
/// Errors: an input error "`key` must be a number or a nonfinite tag" otherwise.
fn read_number(value: &Value, key: &str) -> Result<f64> {
    if let Some(number) = value.as_f64() {
        return Ok(number);
    }
    let tag = value.as_object().filter(|tag| {
        tag.len() == 2 && tag.get("state").and_then(Value::as_str) == Some("nonfinite")
    });
    match tag.and_then(|tag| tag.get("value")).and_then(Value::as_str) {
        Some("positive_infinity") => Ok(f64::INFINITY),
        Some("negative_infinity") => Ok(f64::NEG_INFINITY),
        Some("nan") => Ok(f64::NAN),
        _ => Err(invalid(format!(
            "{key} must be a number or a nonfinite tag"
        ))),
    }
}

/// Return a nonnegative JSON integer as an index, or an input error "`key` must hold nonnegative integers".
fn read_index(value: &Value, key: &str) -> Result<usize> {
    value
        .as_u64()
        .and_then(|index| usize::try_from(index).ok())
        .ok_or_else(|| invalid(format!("{key} must hold nonnegative integers")))
}

/// Return a JSON list of `size` numbers or nonfinite tags.
/// Errors: an input error "`key` must hold `size` numbers", or the errors of [`read_number`].
fn read_vector(value: &Value, key: &str, size: usize) -> Result<Vec<f64>> {
    let items = read_list(value, key)?;
    if items.len() != size {
        return Err(invalid(format!("{key} must hold {size} numbers")));
    }
    items.iter().map(|item| read_number(item, key)).collect()
}

/// Return a JSON list of rows as a matrix with `columns` entries per row; an empty list gives zero rows.
/// Errors: the errors of [`read_vector`] for a row.
fn read_matrix(value: &Value, key: &str, columns: usize) -> Result<Array2<f64>> {
    let rows = read_list(value, key)?;
    let mut values = Vec::with_capacity(rows.len() * columns);
    for row in rows {
        values.extend(read_vector(row, key, columns)?);
    }
    Array2::from_shape_vec((rows.len(), columns), values)
        .map_err(|error| invalid(format!("{key}: {error}")))
}

/// Return a JSON list of texts.
/// Errors: an input error "`key` must be a JSON list" or "`key` must be text".
fn read_names(value: &Value, key: &str) -> Result<Vec<String>> {
    read_list(value, key)?
        .iter()
        .map(|item| read_text(item, key))
        .collect()
}

/// Return `#rrggbb` text (hexadecimal digits in either letter case) as red, green, and blue channels.
/// Errors: an input error "`key` must be #rrggbb text" for any other text.
fn read_color(value: &Value, key: &str) -> Result<[u8; 3]> {
    let text = read_text(value, key)?;
    let digits = text.strip_prefix('#').filter(|digits| {
        digits.len() == 6 && digits.chars().all(|digit| digit.is_ascii_hexdigit())
    });
    let Some(digits) = digits else {
        return Err(invalid(format!("{key} must be #rrggbb text")));
    };
    let channel = |start: usize| {
        u8::from_str_radix(&digits[start..start + 2], 16)
            .map_err(|_| invalid(format!("{key} must be #rrggbb text")))
    };
    Ok([channel(0)?, channel(2)?, channel(4)?])
}
