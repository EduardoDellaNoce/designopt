//! Validate complete configurations and estimate work before allocating projection arrays.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::inputs::InputSource;
use crate::{
    ConfigurationStatus, InputProvider, InputSnapshot, ProjectionSampling, Result, XRayError,
};
use designopt_core::DesignBox;
use designopt_sso::{BoxSsoOptions, RequirementSpace};
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_DOMAIN: AtomicU64 = AtomicU64::new(1);

/// One finite design interval and its contained, possibly fixed, solution interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignVariable {
    pub name: String,
    pub display_name: String,
    pub description: String,
    pub unit: String,
    pub lower: f64,
    pub upper: f64,
    pub box_lower: f64,
    pub box_upper: f64,
}

impl DesignVariable {
    /// Construct a named finite variable; require lower < upper and contained solution bounds.
    /// Return a validated record. Display name defaults to the machine-readable name.
    pub fn new(
        name: impl Into<String>,
        lower: f64,
        upper: f64,
        box_lower: f64,
        box_upper: f64,
    ) -> Result<Self> {
        let name = name.into();
        let value = Self {
            display_name: name.clone(),
            name,
            description: String::new(),
            unit: String::new(),
            lower,
            upper,
            box_lower,
            box_upper,
        };
        value.validate()?;
        Ok(value)
    }

    /// Validate nonempty names, representable positive design width, and contained solution bounds.
    pub fn validate(&self) -> Result<()> {
        valid_name(&self.name)?;
        if [self.lower, self.upper, self.box_lower, self.box_upper]
            .iter()
            .any(|x| !x.is_finite())
            || self.lower >= self.upper
            || !(self.upper - self.lower).is_finite()
            || self.box_lower < self.lower
            || self.box_lower > self.box_upper
            || self.box_upper > self.upper
        {
            return Err(XRayError::InvalidInput(format!(
                "variable {} requires finite ordered, contained bounds and finite positive design width",
                self.name
            )));
        }
        Ok(())
    }

    /// Return the display name and optional physical unit for axes and inspection.
    pub fn label(&self) -> String {
        let name = if self.display_name.is_empty() {
            &self.name
        } else {
            &self.display_name
        };
        if self.unit.is_empty() {
            name.clone()
        } else {
            format!("{name} [{}]", self.unit)
        }
    }
}

/// One quantity of interest, with inclusive measure limits and display metadata.
/// Signed infinite limits remove a side. An inactive quantity still preserves model rejection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantityOfInterest {
    pub name: String,
    pub display_name: String,
    pub description: String,
    pub unit: String,
    #[serde(with = "crate::wire::float")]
    pub lower: f64,
    #[serde(with = "crate::wire::float")]
    pub upper: f64,
    pub active: bool,
    pub violation_color: [u8; 3],
    pub violation_text: String,
}

impl QuantityOfInterest {
    /// Construct a named quantity with ordered non-NaN limits, active by default.
    /// Return a validated record. Infinite limits disable the corresponding side.
    pub fn new(name: impl Into<String>, lower: f64, upper: f64) -> Result<Self> {
        let name = name.into();
        let value = Self {
            display_name: name.clone(),
            name,
            description: String::new(),
            unit: String::new(),
            lower,
            upper,
            active: true,
            violation_color: [230, 90, 70],
            violation_text: "violated".into(),
        };
        value.validate()?;
        Ok(value)
    }

    /// Reject an empty name, NaN limits, reversed limits, or restrictive infinite limits.
    /// Positive infinite lower and negative infinite upper limits have no finite satisfying measure.
    pub fn validate(&self) -> Result<()> {
        valid_name(&self.name)?;
        if self.lower.is_nan()
            || self.upper.is_nan()
            || self.lower > self.upper
            || self.lower == f64::INFINITY
            || self.upper == f64::NEG_INFINITY
        {
            return Err(XRayError::InvalidInput(format!(
                "quantity {} requires ordered inclusive limits",
                self.name
            )));
        }
        Ok(())
    }
}

/// One named finite constant, passed in declared order to measure evaluators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignParameter {
    pub name: String,
    pub value: f64,
    pub unit: String,
    pub description: String,
}

impl DesignParameter {
    /// Construct a named finite scalar parameter; return an error for empty names or nonfinite values.
    pub fn new(name: impl Into<String>, value: f64) -> Result<Self> {
        let result = Self {
            name: name.into(),
            value,
            unit: String::new(),
            description: String::new(),
        };
        valid_name(&result.name)?;
        if !value.is_finite() {
            return Err(XRayError::InvalidInput("parameter must be finite".into()));
        }
        Ok(result)
    }
}

/// Bounds on library-owned work. Evaluator allocations and GUI driver memory remain external.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XRayResourceLimits {
    pub maximum_variables: usize,
    pub maximum_quantities: usize,
    pub maximum_pairs: usize,
    pub maximum_samples_per_pair: usize,
    pub maximum_total_evaluations: usize,
    pub maximum_memory_bytes: usize,
    pub maximum_output_rows: usize,
    pub maximum_output_bytes: usize,
    pub maximum_wall_time_seconds: f64,
}

impl Default for XRayResourceLimits {
    /// Bound a study to 128 variables, 512 pairs, two million rows, and 512 MiB estimated arrays.
    fn default() -> Self {
        Self {
            maximum_variables: 128,
            maximum_quantities: 256,
            maximum_pairs: 512,
            maximum_samples_per_pair: 250_000,
            maximum_total_evaluations: 2_000_000,
            maximum_memory_bytes: 512 * 1024 * 1024,
            maximum_output_rows: 2_000_000,
            maximum_output_bytes: 200 * 1024 * 1024,
            maximum_wall_time_seconds: 3600.0,
        }
    }
}

impl XRayResourceLimits {
    /// Require positive counts and a positive finite representable cooperative time limit.
    pub fn validate(&self) -> Result<()> {
        if [
            self.maximum_variables,
            self.maximum_quantities,
            self.maximum_pairs,
            self.maximum_samples_per_pair,
            self.maximum_total_evaluations,
            self.maximum_memory_bytes,
            self.maximum_output_rows,
            self.maximum_output_bytes,
        ]
        .contains(&0)
            || !self.maximum_wall_time_seconds.is_finite()
            || self.maximum_wall_time_seconds <= 0.0
            || std::time::Duration::try_from_secs_f64(self.maximum_wall_time_seconds).is_err()
        {
            return Err(XRayError::InvalidInput(
                "resource limits must be positive and representable".into(),
            ));
        }
        Ok(())
    }
}

/// Choose the requirement color for a sample violating several performance quantities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MarkerCriterion {
    /// Select the largest active deficit; the first tied requirement wins.
    #[default]
    Worst,
    /// Choose uniformly among the active violated requirements using the run generator.
    Random,
}

/// Complete declared numerical and display inputs. Edit a copy, then install it atomically.
/// Evaluator IDs identify registered Rust code. They never import Python or dynamic source text.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XRayConfig {
    pub variables: Vec<DesignVariable>,
    pub quantities: Vec<QuantityOfInterest>,
    pub physical_quantities: Vec<QuantityOfInterest>,
    pub parameters: Vec<DesignParameter>,
    pub desired_pairs: Vec<[usize; 2]>,
    pub evaluator_id: String,
    pub evaluator_version: String,
    /// Compiled projection sampler and copied numerical options. The default is independent uniform box sampling.
    #[serde(default)]
    pub projection_sampling: ProjectionSampling,
    /// One-based native monitor ordinal. The interactive launcher clamps it to the available monitor count.
    #[serde(default = "default_monitor")]
    pub monitor: usize,
    /// Maximum projection columns in the native GUI. Narrow windows reduce this count without dropping samples.
    #[serde(default = "default_plot_columns")]
    pub maximum_number_of_plots_per_row: usize,
    pub samples_per_pair: usize,
    pub batch_size: usize,
    pub requirement_space: RequirementSpace,
    pub marker_criterion: MarkerCriterion,
    pub retain_raw_measures: bool,
    pub optimization_options: BoxSsoOptions,
    pub limits: XRayResourceLimits,
}

impl XRayConfig {
    /// Construct defaults from named variables, performance quantities, and compiled evaluator identity.
    /// Select all unordered variable pairs. Require at least two variables and a valid work plan.
    pub fn new(
        variables: Vec<DesignVariable>,
        quantities: Vec<QuantityOfInterest>,
        evaluator_id: impl Into<String>,
    ) -> Result<Self> {
        if variables.len() > XRayResourceLimits::default().maximum_variables {
            return Err(XRayError::InvalidInput(
                "variable count exceeds default limits before pair allocation".into(),
            ));
        }
        let pairs = (0..variables.len())
            .flat_map(|i| ((i + 1)..variables.len()).map(move |j| [i, j]))
            .collect();
        Self::with_pairs(variables, quantities, evaluator_id, pairs)
    }

    /// Construct defaults with an explicit ordered pair subset, avoiding unnecessary all-pair work in large domains.
    /// Require distinct valid indices per pair, no exact duplicate pairs, and a valid bounded work plan.
    pub fn with_pairs(
        variables: Vec<DesignVariable>,
        quantities: Vec<QuantityOfInterest>,
        evaluator_id: impl Into<String>,
        pairs: Vec<[usize; 2]>,
    ) -> Result<Self> {
        let result = Self {
            variables,
            quantities,
            physical_quantities: vec![],
            parameters: vec![],
            desired_pairs: pairs,
            evaluator_id: evaluator_id.into(),
            evaluator_version: "1".into(),
            projection_sampling: ProjectionSampling::default(),
            monitor: default_monitor(),
            maximum_number_of_plots_per_row: default_plot_columns(),
            samples_per_pair: 3000,
            batch_size: 10_000,
            requirement_space: RequirementSpace::Omega2,
            marker_criterion: MarkerCriterion::Worst,
            retain_raw_measures: true,
            optimization_options: BoxSsoOptions::default(),
            limits: XRayResourceLimits::default(),
        };
        result.validate()?;
        Ok(result)
    }

    /// Validate records, unique names and pairs, evaluator identity, options, and bounded projection work.
    pub fn validate(&self) -> Result<()> {
        self.limits.validate()?;
        valid_name(&self.evaluator_id)?;
        valid_name(&self.evaluator_version)?;
        self.projection_sampling.validate()?;
        if self.monitor == 0 || self.maximum_number_of_plots_per_row == 0 {
            return Err(XRayError::InvalidInput(
                "monitor must be one-based and projection columns must be positive".into(),
            ));
        }
        if self.variables.len() < 2
            || self.variables.len() > self.limits.maximum_variables
            || self
                .quantities
                .len()
                .saturating_add(self.physical_quantities.len())
                > self.limits.maximum_quantities
        {
            return Err(XRayError::InvalidInput(
                "variable or quantity count is outside resource limits".into(),
            ));
        }
        unique_names(self.variables.iter().map(|x| x.name.as_str()))?;
        unique_names(
            self.quantities
                .iter()
                .chain(&self.physical_quantities)
                .map(|x| x.name.as_str()),
        )?;
        unique_names(self.parameters.iter().map(|x| x.name.as_str()))?;
        for x in &self.variables {
            x.validate()?;
        }
        for x in self.quantities.iter().chain(&self.physical_quantities) {
            x.validate()?;
        }
        for x in &self.parameters {
            if !x.value.is_finite() {
                return Err(XRayError::InvalidInput(
                    "parameter values must be finite".into(),
                ));
            }
        }
        let mut seen = BTreeSet::new();
        for &[a, b] in &self.desired_pairs {
            if a >= self.variables.len()
                || b >= self.variables.len()
                || a == b
                || !seen.insert([a, b])
            {
                return Err(XRayError::InvalidInput(
                    "projection pairs require distinct valid indices and no exact duplicates"
                        .into(),
                ));
            }
        }
        if self.desired_pairs.is_empty() || self.batch_size == 0 {
            return Err(XRayError::InvalidInput(
                "select at least one pair and a positive evaluation batch size".into(),
            ));
        }
        self.optimization_options.validate()?;
        self.plan_workload()?;
        Ok(())
    }

    /// Estimate sample, evaluator, retained-channel, and working-array work with checked integer arithmetic.
    /// Return an error before sampling when rows, memory, or declared exports exceed configured limits.
    pub fn plan_workload(&self) -> Result<XRayWorkPlan> {
        let rows = checked_mul(self.desired_pairs.len(), self.samples_per_pair)?;
        let q = self.quantities.len() + self.physical_quantities.len();
        let channels = checked_mul(q, if self.retain_raw_measures { 3 } else { 2 })?;
        let row_bytes = checked_mul(
            self.variables
                .len()
                .checked_add(channels)
                .and_then(|v| v.checked_add(10))
                .ok_or_else(overflow)?,
            8,
        )?;
        let retained = checked_mul(rows, row_bytes)?;
        let memory = retained
            .checked_mul(2)
            .ok_or_else(overflow)?
            .checked_add(checked_mul(
                self.batch_size.min(self.samples_per_pair),
                row_bytes.checked_mul(2).ok_or_else(overflow)?,
            )?)
            .ok_or_else(overflow)?;
        let export = checked_mul(rows, checked_mul(self.variables.len() + channels + 12, 32)?)?;
        if self.samples_per_pair == 0
            || self.samples_per_pair > self.limits.maximum_samples_per_pair
            || self.desired_pairs.len() > self.limits.maximum_pairs
            || rows > self.limits.maximum_total_evaluations
            || rows > self.limits.maximum_output_rows
            || memory > self.limits.maximum_memory_bytes
            || export > self.limits.maximum_output_bytes
        {
            return Err(XRayError::InvalidInput(
                "projection request exceeds configured row, pair, memory, or export limits".into(),
            ));
        }
        Ok(XRayWorkPlan {
            pairs: self.desired_pairs.clone(),
            samples_per_pair: self.samples_per_pair,
            sample_count: rows,
            evaluation_count: rows,
            memory_estimate_bytes: memory,
            export_byte_estimate: export,
            hard_deadline_enforced: false,
        })
    }

    /// Return the finite outer design box with one coordinate per declared variable.
    pub fn design_space(&self) -> Result<DesignBox> {
        Ok(DesignBox::new(
            Array1::from_iter(self.variables.iter().map(|x| x.lower)),
            Array1::from_iter(self.variables.iter().map(|x| x.upper)),
        )?)
    }

    /// Return the contained selected solution box. Fixed solution coordinates are valid.
    pub fn solution_box(&self) -> Result<DesignBox> {
        Ok(DesignBox::new(
            Array1::from_iter(self.variables.iter().map(|x| x.box_lower)),
            Array1::from_iter(self.variables.iter().map(|x| x.box_upper)),
        )?)
    }

    /// Serialize only result-affecting configuration, including work limits and sampler options.
    /// Display names, descriptions, units, colors, violation text, monitor, and grid layout do not change numerical evidence.
    pub fn numerical_configuration(&self) -> Result<String> {
        let mut numerical = self.clone();
        numerical.monitor = default_monitor();
        numerical.maximum_number_of_plots_per_row = default_plot_columns();
        for variable in &mut numerical.variables {
            variable.display_name.clear();
            variable.description.clear();
            variable.unit.clear();
        }
        for quantity in numerical
            .quantities
            .iter_mut()
            .chain(&mut numerical.physical_quantities)
        {
            quantity.display_name.clear();
            quantity.description.clear();
            quantity.unit.clear();
            quantity.violation_color = [0, 0, 0];
            quantity.violation_text.clear();
        }
        for parameter in &mut numerical.parameters {
            parameter.description.clear();
            parameter.unit.clear();
        }
        serde_json::to_string(&numerical)
            .map_err(|error| XRayError::InvalidInput(error.to_string()))
    }

    /// Apply current display fields by stable record name while preserving all producing numerical inputs.
    /// Unmatched historical records retain their producing labels. This never changes bounds, activation, limits, or sample data.
    pub fn with_display_from(&self, current: &Self) -> Self {
        let mut displayed = self.clone();
        displayed.monitor = current.monitor;
        displayed.maximum_number_of_plots_per_row = current.maximum_number_of_plots_per_row;
        for variable in &mut displayed.variables {
            if let Some(source) = current
                .variables
                .iter()
                .find(|source| source.name == variable.name)
            {
                variable.display_name.clone_from(&source.display_name);
                variable.description.clone_from(&source.description);
                variable.unit.clone_from(&source.unit);
            }
        }
        for (quantities, sources) in [
            (&mut displayed.quantities, &current.quantities),
            (
                &mut displayed.physical_quantities,
                &current.physical_quantities,
            ),
        ] {
            for quantity in quantities {
                if let Some(source) = sources.iter().find(|source| source.name == quantity.name) {
                    quantity.display_name.clone_from(&source.display_name);
                    quantity.description.clone_from(&source.description);
                    quantity.unit.clone_from(&source.unit);
                    quantity.violation_color = source.violation_color;
                    quantity.violation_text.clone_from(&source.violation_text);
                }
            }
        }
        for parameter in &mut displayed.parameters {
            if let Some(source) = current
                .parameters
                .iter()
                .find(|source| source.name == parameter.name)
            {
                parameter.description.clone_from(&source.description);
                parameter.unit.clone_from(&source.unit);
            }
        }
        displayed
    }
}

/// Preflight counts and estimates. In-process evaluation cannot enforce a hard deadline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XRayWorkPlan {
    pub pairs: Vec<[usize; 2]>,
    pub samples_per_pair: usize,
    pub sample_count: usize,
    pub evaluation_count: usize,
    pub memory_estimate_bytes: usize,
    pub export_byte_estimate: usize,
    pub hard_deadline_enforced: bool,
}

/// A validated domain with identity and an increasing revision counter.
/// Cloning retains identity so background jobs can compute against an independent snapshot.
#[derive(Debug, Clone)]
pub struct XRayDomain {
    config: XRayConfig,
    identity: u64,
    revision: u64,
    evaluator_inputs: InputSource,
    sampler_inputs: InputSource,
}

impl XRayDomain {
    /// Validate a complete configuration and assign a fresh process-local domain identity.
    pub fn new(config: XRayConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            identity: NEXT_DOMAIN.fetch_add(1, Ordering::Relaxed),
            revision: 0,
            evaluator_inputs: InputSource::Undeclared,
            sampler_inputs: InputSource::Undeclared,
        })
    }
    /// Return the immutable live configuration; callers edit a clone before replacement.
    pub fn config(&self) -> &XRayConfig {
        &self.config
    }
    /// Return the process-local identity used to reject cross-domain results.
    pub fn identity(&self) -> u64 {
        self.identity
    }
    /// Return the numerical-input revision. Display-only replacements preserve this value.
    pub fn revision(&self) -> u64 {
        self.revision
    }
    /// Validate and atomically install a complete replacement. Failure leaves the domain unchanged.
    pub fn replace_config(&mut self, config: XRayConfig) -> Result<()> {
        config.validate()?;
        let revision =
            if config.numerical_configuration()? == self.config.numerical_configuration()? {
                self.revision
            } else {
                self.revision.checked_add(1).ok_or_else(overflow)?
            };
        self.config = config;
        self.revision = revision;
        Ok(())
    }
    /// Replace solution bounds after checking dimensions and containment; return a new revision.
    pub fn set_solution_box(&mut self, bounds: &DesignBox) -> Result<()> {
        if bounds.dimension() != self.config.variables.len() {
            return Err(XRayError::InvalidInput(
                "solution box dimension mismatch".into(),
            ));
        }
        let mut config = self.config.clone();
        for (i, x) in config.variables.iter_mut().enumerate() {
            x.box_lower = bounds.lower()[i];
            x.box_upper = bounds.upper()[i];
        }
        self.replace_config(config)
    }
    /// Bind an optional live evaluator-input observer without importing executable code.
    /// Validate a declaration before installation. Future declared changes invalidate evidence without a domain revision change.
    pub fn set_evaluator_input_provider(&mut self, provider: Option<InputProvider>) -> Result<()> {
        let source = provider.map_or(InputSource::Undeclared, InputSource::Live);
        let _ = source.capture()?;
        self.evaluator_inputs = source;
        Ok(())
    }
    /// Bind optional live input declarations for a custom sampler. Exclude counters and caches from this record.
    pub fn set_sampler_input_provider(&mut self, provider: Option<InputProvider>) -> Result<()> {
        let source = provider.map_or(InputSource::Undeclared, InputSource::Live);
        let _ = source.capture()?;
        self.sampler_inputs = source;
        Ok(())
    }
    /// Copy the evaluator's declared input values. None means no declaration, rather than a verified empty model.
    pub fn evaluator_input_snapshot(&self) -> Result<Option<InputSnapshot>> {
        self.evaluator_inputs.capture()
    }
    /// Copy a custom sampler's declared input values. Built-in code requires no external mutable collaborator.
    pub fn sampler_input_snapshot(&self) -> Result<Option<InputSnapshot>> {
        self.sampler_inputs.capture()
    }
    /// Freeze declared collaborator values and copy configuration while retaining domain identity and numerical revision.
    /// Pair this copy with a registry input-aware factory to construct an independent evaluator from the frozen values.
    pub fn snapshot(&self) -> Result<Self> {
        self.snapshot_collaborators(true, true)
    }
    /// Freeze only collaborators whose factories accept captured inputs; retain live observers for shared collaborators.
    pub(crate) fn snapshot_collaborators(&self, evaluator: bool, sampler: bool) -> Result<Self> {
        let mut snapshot = self.clone();
        if evaluator {
            snapshot.evaluator_inputs = InputSource::Captured(self.evaluator_input_snapshot()?);
        }
        if sampler {
            snapshot.sampler_inputs = InputSource::Captured(self.sampler_input_snapshot()?);
        }
        Ok(snapshot)
    }
    /// Report whether an explicitly attached evaluator observer is live rather than imported data.
    pub(crate) fn evaluator_input_observer_live(&self) -> bool {
        self.evaluator_inputs.is_live()
    }
    /// Report whether an explicitly attached sampler observer is live rather than imported data.
    pub(crate) fn sampler_input_observer_live(&self) -> bool {
        self.sampler_inputs.is_live()
    }
    /// Retain archived declarations without attaching a live model. Restoration cannot certify current executable inputs.
    pub(crate) fn restore_input_snapshots(
        &mut self,
        evaluator: Option<InputSnapshot>,
        sampler: Option<InputSnapshot>,
    ) -> Result<()> {
        if let Some(inputs) = &evaluator {
            inputs.validate()?;
        }
        if let Some(inputs) = &sampler {
            inputs.validate()?;
        }
        self.evaluator_inputs = InputSource::Captured(evaluator);
        self.sampler_inputs = InputSource::Captured(sampler);
        Ok(())
    }
    /// Compare producing numerical inputs to live observations. Unknown collaborator inputs remain explicitly unverifiable.
    pub fn configuration_status(
        &self,
        producing: Option<&ConfigurationStamp>,
    ) -> Result<ConfigurationStatus> {
        let current = self.stamp()?;
        let inputs_match = producing.is_some_and(|producing| producing == &current);
        let evaluator_inputs_verifiable = self.evaluator_inputs.is_live()
            && current
                .evaluator_inputs
                .as_ref()
                .is_some_and(|inputs| inputs.complete)
            && producing
                .and_then(|stamp| stamp.evaluator_inputs.as_ref())
                .is_some_and(|inputs| inputs.complete);
        let producing_builtin_sampler = producing
            .map(|stamp| {
                serde_json::from_str::<XRayConfig>(&stamp.numerical_configuration)
                    .map(|config| config.projection_sampling.is_builtin())
                    .map_err(|error| {
                        XRayError::InvalidInput(format!(
                            "invalid producing numerical configuration: {error}"
                        ))
                    })
            })
            .transpose()?
            .unwrap_or(false);
        let sampler_inputs_verifiable = (self.config.projection_sampling.is_builtin()
            && producing_builtin_sampler)
            || (self.sampler_inputs.is_live()
                && current
                    .sampler_inputs
                    .as_ref()
                    .is_some_and(|inputs| inputs.complete)
                && producing
                    .and_then(|stamp| stamp.sampler_inputs.as_ref())
                    .is_some_and(|inputs| inputs.complete));
        Ok(ConfigurationStatus {
            producing_inputs_available: producing.is_some(),
            inputs_match,
            inputs_changed: producing.is_some() && !inputs_match,
            provenance_verifiable: producing.is_some()
                && evaluator_inputs_verifiable
                && sampler_inputs_verifiable,
            evaluator_inputs_verifiable,
            sampler_inputs_verifiable: producing.is_some() && sampler_inputs_verifiable,
            results_are_stale: producing.is_some() && !inputs_match,
        })
    }
    /// Capture full producing metadata separately from numerical inputs used for freshness.
    /// Only declared collaborator values can be compared. Captures do not include runtime counters or caches unless misdeclared.
    pub fn stamp(&self) -> Result<ConfigurationStamp> {
        Ok(ConfigurationStamp {
            domain_identity: self.identity,
            domain_revision: self.revision,
            configuration: serde_json::to_string(&self.config)
                .map_err(|e| XRayError::InvalidInput(e.to_string()))?,
            numerical_configuration: self.config.numerical_configuration()?,
            evaluator_inputs: self.evaluator_input_snapshot()?,
            sampler_inputs: self.sampler_input_snapshot()?,
        })
    }
}

impl XRayDomain {
    /// Observe a declaration inside the job clock. A slow observer cannot permit an over-deadline model call.
    pub(crate) fn stamp_checked(&self, control: &crate::JobControl) -> Result<ConfigurationStamp> {
        control.check()?;
        let stamp = self.stamp()?;
        control.check()?;
        Ok(stamp)
    }
}
/// Declared producing inputs for freshness checks. Model-internal hidden state is outside this contract.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigurationStamp {
    pub domain_identity: u64,
    pub domain_revision: u64,
    pub configuration: String,
    pub numerical_configuration: String,
    pub evaluator_inputs: Option<InputSnapshot>,
    pub sampler_inputs: Option<InputSnapshot>,
}

impl PartialEq for ConfigurationStamp {
    /// Compare identity, numerical revision, numerical inputs, and collaborator declarations; ignore display-only differences.
    fn eq(&self, other: &Self) -> bool {
        self.domain_identity == other.domain_identity
            && self.domain_revision == other.domain_revision
            && self.numerical_configuration == other.numerical_configuration
            && self.evaluator_inputs == other.evaluator_inputs
            && self.sampler_inputs == other.sampler_inputs
    }
}
impl Eq for ConfigurationStamp {}

/// Load a configuration from an external source such as a native workbook reader.
pub trait ConfigurationSource {
    /// Read source data, apply the supplied resource limits, and return a validated complete configuration.
    fn read_configuration(&self, limits: &XRayResourceLimits) -> Result<XRayConfig>;
}

/// Reject a blank machine-readable name.
fn valid_name(name: &str) -> Result<()> {
    if name.trim().is_empty() {
        Err(XRayError::InvalidInput(
            "names must contain non-space text".into(),
        ))
    } else {
        Ok(())
    }
}
/// Reject blank or repeated names within one declared record group.
fn unique_names<'a>(names: impl Iterator<Item = &'a str>) -> Result<()> {
    let mut seen = BTreeSet::new();
    for name in names {
        valid_name(name)?;
        if !seen.insert(name) {
            return Err(XRayError::InvalidInput(format!("duplicate name: {name}")));
        }
    }
    Ok(())
}
/// Multiply bounded work counts without wrapping platform-sized integers.
pub(crate) fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(overflow)
}
/// Describe count arithmetic overflow without allocating an array.
fn overflow() -> XRayError {
    XRayError::InvalidInput("requested work exceeds addressable size".into())
}

/// Select the first native monitor when serialized inputs omit this display preference.
fn default_monitor() -> usize {
    1
}
/// Arrange at most three projection columns when serialized inputs omit the layout preference.
fn default_plot_columns() -> usize {
    3
}
