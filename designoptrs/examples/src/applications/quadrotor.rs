//! Thirteen-variable quadrotor responses and empirical component and fleet costs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::PI;
use std::time::Instant;

use designopt_core::{DesignOptError, MappingResponse, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};
use serde::Serialize;

use crate::applications::{
    CatalogueBoundarySource, CatalogueTolerance, QuadrotorCatalogues, QuadrotorComponent,
};

/// Performance column names for the model's five physical responses.
pub const QUADROTOR_PERFORMANCE_NAMES: [&str; 5] = [
    "thrust_to_weight_ratio",
    "conditional_ideal_hover_minutes",
    "maximum_speed_m_per_s",
    "propeller_collision_clearance_m",
    "package_size_inches",
];

/// Physical feasibility and fleet-cost component column order.
pub const QUADROTOR_COMPONENT_NAMES: [&str; 5] = ["motor", "frame", "esc", "battery", "propeller"];

/// Validated payload and supply voltage shared by every design row.
///
/// Listed component masses do not include the payload.
#[derive(Debug, Clone, Copy)]
pub struct QuadrotorConfig {
    payload_mass_grams: f64,
    battery_voltage: f64,
}

impl QuadrotorConfig {
    /// Construct a model configuration from a payload mass in grams, with the supply voltage 24 V.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a negative or nonfinite payload mass.
    pub fn new(payload_mass_grams: f64) -> Result<Self> {
        if !payload_mass_grams.is_finite() || payload_mass_grams < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "payload_mass_grams must be finite and nonnegative".into(),
            ));
        }
        Ok(Self {
            payload_mass_grams,
            battery_voltage: 24.0,
        })
    }

    /// Return the carried payload mass, in grams, applied to every design row.
    pub fn payload_mass_grams(&self) -> f64 {
        self.payload_mass_grams
    }

    /// Set the supply voltage in volts and return this configuration.
    ///
    /// The voltage bounds motor speed and sets stored battery energy. Default: 24 V.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a nonpositive or nonfinite voltage.
    pub fn with_battery_voltage(mut self, battery_voltage: f64) -> Result<Self> {
        if !battery_voltage.is_finite() || battery_voltage <= 0.0 {
            return Err(DesignOptError::InvalidInput(
                "battery_voltage must be positive and finite".into(),
            ));
        }
        self.battery_voltage = battery_voltage;
        Ok(self)
    }

    /// Return the positive finite supply voltage in volts, shared by every design row.
    pub fn battery_voltage(&self) -> f64 {
        self.battery_voltage
    }
}

/// Catalogue projection allowance and the choice to keep diagnostics.
#[derive(Debug, Clone, Copy, Default)]
pub struct QuadrotorOptions {
    /// Retain elapsed time, catalogue sources and facet counts, and physical intermediate values per design
    /// ([`QuadrotorDiagnostics`]). Default: `false`.
    pub keep_diagnostics: bool,
    /// Allowance of the catalogue scores. Default: [`CatalogueTolerance::LocalRoundoff`].
    pub catalogue_tolerance: CatalogueTolerance,
}

/// Physical intermediates for one accepted finite design response.
#[derive(Debug, Clone, Serialize)]
pub struct QuadrotorSampleDiagnostics {
    /// Complete component mass plus payload in kilograms.
    pub total_mass_kg: f64,
    /// Gravitational force in newtons, using `9.81 m/s^2`.
    pub weight_n: f64,
    /// Available current per motor, limited by motor, controller, and one quarter of battery current.
    pub limiting_current_a: f64,
    /// Ideal motor torque constant in newton-metres per ampere.
    pub motor_torque_constant_nm_per_a: f64,
    /// Available torque per motor, in newton-metres.
    pub maximum_torque_per_motor_nm: f64,
    /// Source-model propeller thrust coefficient.
    pub thrust_coefficient: f64,
    /// Source-model propeller torque coefficient.
    pub torque_coefficient: f64,
    /// Accepted rotational frequency after both speed bounds, in revolutions per second.
    pub rotational_frequency_per_s: f64,
    /// Combined thrust of four motors in newtons.
    pub maximum_thrust_n: f64,
    /// Available horizontal force, in newtons; zero when thrust cannot support weight.
    pub horizontal_force_n: f64,
    /// Source inclination `asin(weight/thrust)` in radians when hover is possible; zero otherwise.
    pub inclination_rad: f64,
    /// Source empirical projected frame area in square metres.
    pub drag_area_m2: f64,
    /// Stored battery energy in joules at the configured supply voltage.
    pub battery_energy_j: f64,
    /// Ideal momentum-theory hover power in watts, whether or not installed thrust can sustain it.
    pub conditional_ideal_hover_power_w: f64,
}

/// Optional diagnostics of the complete batch. The record holds no catalogue product data.
#[derive(Debug, Clone, Serialize)]
pub struct QuadrotorDiagnostics {
    /// Elapsed evaluation time, excluding catalogue construction or explicit file loading.
    pub elapsed_seconds: f64,
    /// Number of evaluated design rows, including zero for an empty valid batch.
    pub design_count: usize,
    /// Number of inward half-space constraints per component, in [`QUADROTOR_COMPONENT_NAMES`] order.
    pub component_facet_counts: [usize; 5],
    /// Whether each boundary came from supplied facets or native point fitting.
    pub component_boundary_sources: [CatalogueBoundarySource; 5],
    /// Physical intermediate values, one record per design row.
    pub samples: Vec<QuadrotorSampleDiagnostics>,
}

/// Motor-speed bounds with one entry per design row.
///
/// Torque balance and motor back electromotive force independently bound speed.
/// The model uses their minimum. Equality leaves the voltage-bound flag false.
#[derive(Debug, Clone, Serialize)]
pub struct QuadrotorSpeedDiagnostics {
    /// Propeller drag equals maximum motor torque at this frequency, in revolutions per second.
    pub torque_limited_speed: Array1<f64>,
    /// Motor no-load frequency `Kv*V/60`, in revolutions per second.
    pub no_load_speed_bound: Array1<f64>,
    /// True where torque-limited frequency strictly exceeds the no-load bound.
    pub voltage_bound_active: Array1<bool>,
    /// Minimum of both frequency bounds, used to calculate thrust.
    pub accepted_rotational_speed: Array1<f64>,
}

/// Finite system responses and catalogue membership scores of a batch of quadrotor designs.
///
/// Performance has five columns: thrust/weight, conditional ideal hover minutes, speed `[m/s]`,
/// collision clearance `[m]`, and package size `[inch]`. Physical feasibility has five component scores.
/// A negative clearance means that the frame and the propellers overlap.
/// The responses stay finite for a design outside a catalogue; only its score rejects it.
/// Nonpositive component scores satisfy the supplied inequalities. They do not establish product availability.
/// Hover time is achievable only when `can_hover` is true; otherwise the speed is exactly zero.
#[derive(Debug, Clone, Serialize)]
pub struct QuadrotorResult {
    performance: Array2<f64>,
    physical_feasibility: Array2<f64>,
    can_hover: Array1<bool>,
    speed_diagnostics: QuadrotorSpeedDiagnostics,
    diagnostics: Option<QuadrotorDiagnostics>,
}

impl QuadrotorResult {
    /// Return five finite performance measures per design in [`QUADROTOR_PERFORMANCE_NAMES`] order.
    pub fn performance(&self) -> &Array2<f64> {
        &self.performance
    }

    /// Return the finite catalogue scores in [`QUADROTOR_COMPONENT_NAMES`] order; a nonpositive score is inside.
    pub fn physical_feasibility(&self) -> &Array2<f64> {
        &self.physical_feasibility
    }

    /// Return whether available thrust supports weight, independently of the conditional energy-duration estimate.
    pub fn can_hover(&self) -> &Array1<bool> {
        &self.can_hover
    }

    /// Return the two speed bounds, active-bound flags, and accepted frequencies for every row.
    /// These arrays are kept also without [`QuadrotorOptions::keep_diagnostics`].
    pub fn speed_diagnostics(&self) -> &QuadrotorSpeedDiagnostics {
        &self.speed_diagnostics
    }

    /// Return the diagnostics, or `None` without [`QuadrotorOptions::keep_diagnostics`].
    pub fn diagnostics(&self) -> Option<&QuadrotorDiagnostics> {
        self.diagnostics.as_ref()
    }

    /// Consume this result and return its performance and physical feasibility as a [`MappingResponse`].
    ///
    /// The diagnostics are dropped.
    ///
    /// # Errors
    ///
    /// The errors of [`MappingResponse::new`].
    pub fn into_mapping_response(self) -> Result<MappingResponse> {
        MappingResponse::new(self.performance, self.physical_feasibility)
    }
}

/// Validated fleet quantity and finite economies-of-scale exponent, with one payload shared by all designs.
#[derive(Debug, Clone)]
pub struct FleetConfig {
    system: QuadrotorConfig,
    number_units: usize,
    economies_of_scale_factor: f64,
    quantities: [f64; 5],
    multipliers: [f64; 5],
}

impl FleetConfig {
    /// Construct a fleet configuration from a payload mass in grams, an aircraft count, and a quantity exponent.
    ///
    /// Component quantities are `4*N, N, N, N, 4*N` for motor, frame, controller, battery, and propeller.
    /// Each cost multiplier is `quantity * quantity^exponent`. The supply voltage is 24 V.
    ///
    /// # Errors
    ///
    /// The errors of [`QuadrotorConfig::new`]. `InvalidInput` for a zero count or a nonfinite exponent.
    /// `Numerical` when a multiplier overflows or underflows to zero.
    pub fn new(
        payload_mass_grams: f64,
        number_units: usize,
        economies_of_scale_factor: f64,
    ) -> Result<Self> {
        let system = QuadrotorConfig::new(payload_mass_grams)?;
        if number_units == 0 || !economies_of_scale_factor.is_finite() {
            return Err(DesignOptError::InvalidInput(
                "fleet count must be positive and the economies-of-scale exponent must be finite"
                    .into(),
            ));
        }
        let units = number_units as f64;
        let quantities = [4.0 * units, units, units, units, 4.0 * units];
        let mut multipliers = [0.0; 5];
        for component in 0..5 {
            multipliers[component] =
                quantities[component] * quantities[component].powf(economies_of_scale_factor);
            positive_finite(multipliers[component], "fleet quantity multiplier")?;
        }
        Ok(Self {
            system,
            number_units,
            economies_of_scale_factor,
            quantities,
            multipliers,
        })
    }

    /// Return the per-aircraft physical configuration with its carried payload in grams.
    pub fn system(&self) -> &QuadrotorConfig {
        &self.system
    }

    /// Set the supply voltage in volts for every aircraft and return this fleet configuration.
    ///
    /// Fleet quantities and cost multipliers do not change.
    ///
    /// # Errors
    ///
    /// The errors of [`QuadrotorConfig::with_battery_voltage`].
    pub fn with_battery_voltage(mut self, battery_voltage: f64) -> Result<Self> {
        self.system = self.system.with_battery_voltage(battery_voltage)?;
        Ok(self)
    }

    /// Return the positive integer number of aircraft. Very large counts use rounded `f64` cost arithmetic.
    pub fn number_units(&self) -> usize {
        self.number_units
    }

    /// Return the finite empirical quantity exponent. A negative exponent reduces effective unit cost with quantity.
    pub fn economies_of_scale_factor(&self) -> f64 {
        self.economies_of_scale_factor
    }
}

/// Optional fleet scaling diagnostics together with the physical diagnostics of the same rows.
#[derive(Debug, Clone, Serialize)]
pub struct FleetDiagnostics {
    /// Elapsed complete fleet evaluation time.
    pub elapsed_seconds: f64,
    /// Positive integer aircraft count.
    pub number_units: usize,
    /// Applied empirical quantity exponent.
    pub economies_of_scale_factor: f64,
    /// Component quantities, in [`QUADROTOR_COMPONENT_NAMES`] order.
    pub component_quantities: [f64; 5],
    /// Component multipliers `quantity * quantity^exponent`.
    pub component_cost_multipliers: [f64; 5],
    /// Physical diagnostics for the same rows and catalogues.
    pub system: QuadrotorDiagnostics,
}

/// Fleet component costs followed by the five system responses of a batch of quadrotor designs.
///
/// Every row is an alternative design used for the entire configured fleet.
#[derive(Debug, Clone, Serialize)]
pub struct IndividualDesignResult {
    performance: Array2<f64>,
    physical_feasibility: Array2<f64>,
    can_hover: Array1<bool>,
    speed_diagnostics: QuadrotorSpeedDiagnostics,
    diagnostics: Option<FleetDiagnostics>,
}

impl IndividualDesignResult {
    /// Return ten finite columns: five component fleet costs, then the system model's five physical responses.
    pub fn performance(&self) -> &Array2<f64> {
        &self.performance
    }

    /// Return the system model's five signed component catalogue scores without cost scaling.
    pub fn physical_feasibility(&self) -> &Array2<f64> {
        &self.physical_feasibility
    }

    /// Return the physical system's thrust-support labels; fleet count does not alter them.
    pub fn can_hover(&self) -> &Array1<bool> {
        &self.can_hover
    }

    /// Return per-aircraft speed bounds and accepted frequencies, without fleet quantity scaling.
    pub fn speed_diagnostics(&self) -> &QuadrotorSpeedDiagnostics {
        &self.speed_diagnostics
    }

    /// Return the fleet diagnostics, or `None` without [`QuadrotorOptions::keep_diagnostics`].
    pub fn diagnostics(&self) -> Option<&FleetDiagnostics> {
        self.diagnostics.as_ref()
    }

    /// Consume this result and return its performance and physical feasibility as a [`MappingResponse`].
    ///
    /// The diagnostics are dropped.
    ///
    /// # Errors
    ///
    /// The errors of [`MappingResponse::new`].
    pub fn into_mapping_response(self) -> Result<MappingResponse> {
        MappingResponse::new(self.performance, self.physical_feasibility)
    }
}

/// Estimate one motor's cost from positive finite speed constants `[rpm/V]`, one value per sample.
///
/// The fit is `159220*kv^-1.3409 + 578.5293*kv^-0.4142`, in the monetary units of the supplier data.
///
/// # Errors
///
/// `InvalidInput` for a nonpositive or nonfinite value.
/// `Numerical` when a cost is not positive and finite.
pub fn motor_cost(speed_constant: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
    component_cost(speed_constant, "motor speed constant", |value| {
        1.5922e5 * value.powf(-1.3409) + 578.5293 * value.powf(-0.4142)
    })
}

/// Estimate one frame's cost from positive finite sizes `[inch]`, one value per sample.
///
/// The fit is `2.7722*size^2 + 18.855`, least squares on the supplier frame rows, with no linear term.
///
/// # Errors
///
/// `InvalidInput` for a nonpositive or nonfinite value.
/// `Numerical` when a cost is not positive and finite.
pub fn frame_cost(size: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
    component_cost(size, "frame size", |value| 2.7722 * value.powi(2) + 18.855)
}

/// Estimate one electronic speed controller's cost from positive finite current ratings `[A]`, one value
/// per sample.
///
/// The fit is `54.4346*exp(0.0177*current)`.
///
/// # Errors
///
/// `InvalidInput` for a nonpositive or nonfinite value.
/// `Numerical` when a cost is not positive and finite.
pub fn esc_cost(current_rating: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
    component_cost(
        current_rating,
        "electronic speed controller current rating",
        |value| 54.4346 * (0.0177 * value).exp(),
    )
}

/// Estimate one battery's cost from positive finite capacities `[mAh]`, one value per sample.
///
/// The fit is `0.0255*capacity + 16.5971`.
///
/// # Errors
///
/// `InvalidInput` for a nonpositive or nonfinite value.
/// `Numerical` when a cost is not positive and finite.
pub fn battery_cost(capacity: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
    component_cost(capacity, "battery capacity", |value| {
        0.0255 * value + 16.5971
    })
}

/// Estimate one propeller's cost from positive finite diameters `[inch]`, one value per sample.
///
/// The cost is the fitted four-propeller cost `4.6038*exp(0.1687*diameter)` divided by four.
///
/// # Errors
///
/// `InvalidInput` for a nonpositive or nonfinite value.
/// `Numerical` when a cost is not positive and finite.
pub fn propeller_cost(diameter: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
    component_cost(diameter, "propeller diameter", |value| {
        4.6038 * (0.1687 * value).exp() / 4.0
    })
}

/// Evaluate positive finite 13-variable component rows against the supplied catalogue boundaries.
///
/// This is [`quadrotor_uav_model_with_options`] with the default [`QuadrotorOptions`].
/// That function states the units and the errors; the [`applications`](crate::applications) module states the
/// physics.
///
/// # Errors
///
/// The errors of [`quadrotor_uav_model_with_options`].
pub fn quadrotor_uav_model(
    designs: ArrayView2<'_, f64>,
    config: &QuadrotorConfig,
    catalogues: &QuadrotorCatalogues,
) -> Result<QuadrotorResult> {
    quadrotor_uav_model_with_options(designs, config, catalogues, &QuadrotorOptions::default())
}

/// Evaluate the quadrotor model with optional physical and catalogue diagnostics.
///
/// Each row is `[motor kv,current,mass, frame size,mass, controller current,mass,
/// battery capacity,current,mass, propeller diameter,pitch,four-set mass]`.
/// The units are `rpm/V`, amperes, grams, inches, and milliampere-hours, as applicable.
/// Mass includes four motors, one frame, one controller, one battery, one propeller set, and payload.
/// The [`applications`](crate::applications) module states the physics, its assumptions, and its limits.
///
/// # Errors
///
/// `InvalidInput` for a row without 13 positive finite values and for an invalid catalogue tolerance.
/// The errors of catalogue classification. `Numerical` for a nonfinite or nonpositive required physical
/// intermediate value, or a nonfinite response.
pub fn quadrotor_uav_model_with_options(
    designs: ArrayView2<'_, f64>,
    config: &QuadrotorConfig,
    catalogues: &QuadrotorCatalogues,
    options: &QuadrotorOptions,
) -> Result<QuadrotorResult> {
    let started = Instant::now();
    validate_samples(designs, 13, "quadrotor designs")?;
    options.catalogue_tolerance.validate()?;
    let mut physical_feasibility = Array2::zeros((designs.nrows(), 5));
    for component in QuadrotorComponent::all() {
        let classification = catalogues.hull(component).classify(
            component_block(designs, component),
            options.catalogue_tolerance,
        )?;
        physical_feasibility
            .column_mut(component.output_column())
            .assign(&classification.score);
    }
    quadrotor_physics(
        designs,
        config,
        catalogues,
        options,
        physical_feasibility,
        started,
    )
}

/// Return the design columns of one component, in its documented column order.
fn component_block(
    designs: ArrayView2<'_, f64>,
    component: QuadrotorComponent,
) -> ArrayView2<'_, f64> {
    let first = component.first_column();
    designs.slice_axis_move(Axis(1), Slice::from(first..first + component.dimension()))
}

/// Evaluate the per-row physics of validated 13-variable designs with their five catalogue scores.
///
/// `designs` passed `validate_samples`. `physical_feasibility` holds one score per design row and component,
/// in [`QUADROTOR_COMPONENT_NAMES`] order, classified with `catalogues` and `options.catalogue_tolerance`.
/// Return the complete [`QuadrotorResult`]; diagnostics use `catalogues` and the time since `started`.
fn quadrotor_physics(
    designs: ArrayView2<'_, f64>,
    config: &QuadrotorConfig,
    catalogues: &QuadrotorCatalogues,
    options: &QuadrotorOptions,
    physical_feasibility: Array2<f64>,
    started: Instant,
) -> Result<QuadrotorResult> {
    let mut performance = Array2::zeros((designs.nrows(), 5));
    let mut can_hover = Array1::from_elem(designs.nrows(), false);
    let mut speed_diagnostics = QuadrotorSpeedDiagnostics {
        torque_limited_speed: Array1::zeros(designs.nrows()),
        no_load_speed_bound: Array1::zeros(designs.nrows()),
        voltage_bound_active: Array1::from_elem(designs.nrows(), false),
        accepted_rotational_speed: Array1::zeros(designs.nrows()),
    };
    let mut retained = options
        .keep_diagnostics
        .then(|| Vec::with_capacity(designs.nrows()));
    for (sample, design) in designs.rows().into_iter().enumerate() {
        let total_mass = positive_finite(
            (4.0 * design[2]
                + design[4]
                + design[6]
                + design[9]
                + design[12]
                + config.payload_mass_grams)
                / 1000.0,
            "total mass kg",
        )?;
        let weight = positive_finite(total_mass * 9.81, "weight N")?;
        let diameter_m = positive_finite(0.0254 * design[10], "propeller diameter m")?;
        let frame_size_m = positive_finite(0.0254 * design[3], "frame size m")?;
        let pitch_m = positive_finite(0.0254 * design[11], "propeller pitch m")?;
        let capacity_coulombs = positive_finite(design[7] * 3.6, "battery charge C")?;
        let torque_constant =
            positive_finite(60.0 / (2.0 * PI * design[0]), "motor torque constant")?;
        let maximum_current = positive_finite(
            design[1].min(design[5]).min(design[8] / 4.0),
            "limiting motor current",
        )?;
        let maximum_torque =
            positive_finite(torque_constant * maximum_current, "maximum motor torque")?;
        let pitch_ratio = (pitch_m - 0.0254) / (7.0 * 0.0254);
        let thrust_coefficient =
            positive_finite(0.04 + 0.03 * pitch_ratio, "propeller thrust coefficient")?;
        let torque_coefficient =
            positive_finite(0.005 + 0.008 * pitch_ratio, "propeller torque coefficient")?;
        let rotational_denominator = positive_finite(
            torque_coefficient * 1.225 * diameter_m.powi(5),
            "propeller rotational denominator",
        )?;
        let torque_limited_speed = positive_finite(
            (maximum_torque / rotational_denominator).sqrt(),
            "torque-limited rotational frequency",
        )?;
        let no_load_speed_bound = positive_finite(
            design[0] * config.battery_voltage / 60.0,
            "no-load rotational frequency",
        )?;
        let rotational_speed = torque_limited_speed.min(no_load_speed_bound);
        speed_diagnostics.torque_limited_speed[sample] = torque_limited_speed;
        speed_diagnostics.no_load_speed_bound[sample] = no_load_speed_bound;
        speed_diagnostics.voltage_bound_active[sample] = torque_limited_speed > no_load_speed_bound;
        speed_diagnostics.accepted_rotational_speed[sample] = rotational_speed;
        let thrust_per_motor = positive_finite(
            thrust_coefficient * 1.225 * rotational_speed.powi(2) * diameter_m.powi(4),
            "thrust per motor N",
        )?;
        let maximum_thrust = positive_finite(4.0 * thrust_per_motor, "maximum thrust N")?;
        let thrust_to_weight = positive_finite(maximum_thrust / weight, "thrust-to-weight ratio")?;
        can_hover[sample] = maximum_thrust >= weight;
        let (horizontal_force, inclination) = if can_hover[sample] {
            let thrust_squared = positive_finite(maximum_thrust.powi(2), "squared thrust")?;
            let weight_squared = positive_finite(weight.powi(2), "squared weight")?;
            (
                (thrust_squared - weight_squared).max(0.0).sqrt(),
                (weight / maximum_thrust).asin(),
            )
        } else {
            (0.0, 0.0)
        };
        let frame_area_base =
            positive_finite(4.5e-4 * design[3].powi(2), "empirical frame area m2")?;
        let drag_area = positive_finite(
            frame_area_base + frame_area_base * inclination.cos(),
            "drag area m2",
        )?;
        let maximum_speed = (2.0 * horizontal_force / (1.225 * 1.1 * drag_area)).sqrt();
        let battery_energy = positive_finite(
            capacity_coulombs * config.battery_voltage,
            "battery energy J",
        )?;
        let total_disc_area = positive_finite(
            4.0 * PI * (diameter_m / 2.0).powi(2),
            "propeller disc area m2",
        )?;
        let hover_power = positive_finite(
            weight.powf(1.5) / (2.0 * 1.225 * total_disc_area).sqrt(),
            "conditional ideal hover power W",
        )?;
        let hover_minutes = positive_finite(
            battery_energy / hover_power / 60.0,
            "conditional ideal hover minutes",
        )?;
        let collision_clearance = frame_size_m - diameter_m;
        let package_size_inches = (frame_size_m * 2.0_f64.sqrt() + diameter_m) / 0.0254;
        let measures = [
            thrust_to_weight,
            hover_minutes,
            maximum_speed,
            collision_clearance,
            package_size_inches,
        ];
        for (column, value) in measures.into_iter().enumerate() {
            if !value.is_finite() {
                return Err(DesignOptError::Numerical(format!(
                    "quadrotor row {sample}, {} is not finite",
                    QUADROTOR_PERFORMANCE_NAMES[column]
                )));
            }
            performance[[sample, column]] = value;
        }
        if let Some(retained) = &mut retained {
            retained.push(QuadrotorSampleDiagnostics {
                total_mass_kg: total_mass,
                weight_n: weight,
                limiting_current_a: maximum_current,
                motor_torque_constant_nm_per_a: torque_constant,
                maximum_torque_per_motor_nm: maximum_torque,
                thrust_coefficient,
                torque_coefficient,
                rotational_frequency_per_s: rotational_speed,
                maximum_thrust_n: maximum_thrust,
                horizontal_force_n: horizontal_force,
                inclination_rad: inclination,
                drag_area_m2: drag_area,
                battery_energy_j: battery_energy,
                conditional_ideal_hover_power_w: hover_power,
            });
        }
    }
    let diagnostics = retained.map(|samples| QuadrotorDiagnostics {
        elapsed_seconds: started.elapsed().as_secs_f64(),
        design_count: designs.nrows(),
        component_facet_counts: QuadrotorComponent::all()
            .map(|component| catalogues.hull(component).facet_count()),
        component_boundary_sources: QuadrotorComponent::all()
            .map(|component| catalogues.hull(component).source()),
        samples,
    });
    Ok(QuadrotorResult {
        performance,
        physical_feasibility,
        can_hover,
        speed_diagnostics,
        diagnostics,
    })
}

/// Evaluate one alternative aircraft design per row and scale its component costs for the configured fleet.
///
/// This is [`drone_individual_design_model_with_options`] with the default [`QuadrotorOptions`].
///
/// # Errors
///
/// The errors of [`drone_individual_design_model_with_options`].
pub fn drone_individual_design_model(
    designs: ArrayView2<'_, f64>,
    config: &FleetConfig,
    catalogues: &QuadrotorCatalogues,
) -> Result<IndividualDesignResult> {
    drone_individual_design_model_with_options(
        designs,
        config,
        catalogues,
        &QuadrotorOptions::default(),
    )
}

/// Evaluate finite positive 13-variable alternatives and optionally retain fleet and physical diagnostics.
///
/// Each empirical single-component cost is scaled by `quantity * quantity^exponent` ([`FleetConfig::new`]).
/// Each row represents a complete fleet alternative, not a different individual aircraft in one heterogeneous fleet.
/// Fleet scaling changes costs only. It never changes per-aircraft performance or catalogue scores.
///
/// # Errors
///
/// The errors of [`quadrotor_uav_model_with_options`] and of the component cost functions, such as
/// [`motor_cost`]. `Numerical` when a scaled cost is not positive and finite.
pub fn drone_individual_design_model_with_options(
    designs: ArrayView2<'_, f64>,
    config: &FleetConfig,
    catalogues: &QuadrotorCatalogues,
    options: &QuadrotorOptions,
) -> Result<IndividualDesignResult> {
    let started = Instant::now();
    let system = quadrotor_uav_model_with_options(designs, &config.system, catalogues, options)?;
    fleet_result(designs, config, system, started)
}

/// Add the fleet component costs of `designs` to the evaluated physical `system` result of the same rows.
/// Return five scaled costs followed by the five system responses; diagnostics use the time since `started`.
fn fleet_result(
    designs: ArrayView2<'_, f64>,
    config: &FleetConfig,
    system: QuadrotorResult,
    started: Instant,
) -> Result<IndividualDesignResult> {
    let cost_values = |component: QuadrotorComponent| {
        designs.column(component.first_column() + component.cost_column())
    };
    let costs = [
        motor_cost(cost_values(QuadrotorComponent::Motor))?,
        frame_cost(cost_values(QuadrotorComponent::Frame))?,
        esc_cost(cost_values(QuadrotorComponent::Esc))?,
        battery_cost(cost_values(QuadrotorComponent::Battery))?,
        propeller_cost(cost_values(QuadrotorComponent::Propeller))?,
    ];
    let mut performance = Array2::zeros((designs.nrows(), 10));
    for (component, values) in costs.iter().enumerate() {
        for sample in 0..designs.nrows() {
            performance[[sample, component]] = positive_finite(
                values[sample] * config.multipliers[component],
                "fleet component cost",
            )?;
        }
    }
    performance
        .slice_axis_mut(Axis(1), Slice::from(5..))
        .assign(&system.performance);
    let diagnostics = system.diagnostics.map(|system| FleetDiagnostics {
        elapsed_seconds: started.elapsed().as_secs_f64(),
        number_units: config.number_units,
        economies_of_scale_factor: config.economies_of_scale_factor,
        component_quantities: config.quantities,
        component_cost_multipliers: config.multipliers,
        system,
    });
    Ok(IndividualDesignResult {
        performance,
        physical_feasibility: system.physical_feasibility,
        can_hover: system.can_hover,
        speed_diagnostics: system.speed_diagnostics,
        diagnostics,
    })
}

/// Last classified block of one component and its catalogue score.
type ScoredBlock = Option<(Array1<f64>, f64)>;

/// A quadrotor model bound to one configuration, one set of catalogues, and fixed options.
///
/// It returns the results of [`quadrotor_uav_model_with_options`] and
/// [`drone_individual_design_model_with_options`], but it reuses a catalogue score when a component block
/// repeats. Searches often repeat blocks: a fixed shared design in every row, or a probe that changes one
/// coordinate of one component.
/// A catalogue score depends only on the block coordinates, the catalogue, and the tolerance, so a block
/// that equals an earlier block bit for bit has the same score. The physics still runs for every row.
///
/// The model remembers the last classified block of each component across calls.
/// Within one call, a block that equals the block of the previous row copies its score.
/// The first row can copy the remembered block of the previous call. Only the other rows are classified,
/// in one catalogue call per component and in row order, so the first classification error stays the same.
pub struct QuadrotorModel<'a> {
    config: QuadrotorConfig,
    catalogues: &'a QuadrotorCatalogues,
    options: QuadrotorOptions,
    /// Last classified block of each component and its score, in [`QUADROTOR_COMPONENT_NAMES`] order.
    last_blocks: [ScoredBlock; 5],
}

impl<'a> QuadrotorModel<'a> {
    /// Bind a physical configuration, catalogues, and options. No design is evaluated.
    pub fn new(
        config: QuadrotorConfig,
        catalogues: &'a QuadrotorCatalogues,
        options: QuadrotorOptions,
    ) -> Self {
        Self {
            config,
            catalogues,
            options,
            last_blocks: Default::default(),
        }
    }

    /// Return the bound physical configuration.
    pub fn config(&self) -> &QuadrotorConfig {
        &self.config
    }

    /// Evaluate positive finite 13-variable rows like [`quadrotor_uav_model_with_options`] with the bound inputs.
    ///
    /// Return the same responses, scores, and labels. Only the timing diagnostics can differ.
    ///
    /// # Errors
    ///
    /// The errors of [`quadrotor_uav_model_with_options`].
    pub fn evaluate(&mut self, designs: ArrayView2<'_, f64>) -> Result<QuadrotorResult> {
        let started = Instant::now();
        validate_samples(designs, 13, "quadrotor designs")?;
        self.options.catalogue_tolerance.validate()?;
        let mut physical_feasibility = Array2::zeros((designs.nrows(), 5));
        for component in QuadrotorComponent::all() {
            let scores = self.component_scores(component, component_block(designs, component))?;
            physical_feasibility
                .column_mut(component.output_column())
                .assign(&scores);
        }
        quadrotor_physics(
            designs,
            &self.config,
            self.catalogues,
            &self.options,
            physical_feasibility,
            started,
        )
    }

    /// Evaluate fleet alternatives like [`drone_individual_design_model_with_options`] with the bound inputs.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `fleet` does not hold the bound payload and voltage, bit for bit.
    /// The errors of [`drone_individual_design_model_with_options`].
    pub fn evaluate_fleet(
        &mut self,
        designs: ArrayView2<'_, f64>,
        fleet: &FleetConfig,
    ) -> Result<IndividualDesignResult> {
        let same_bits = |first: f64, second: f64| first.to_bits() == second.to_bits();
        if !same_bits(
            fleet.system.payload_mass_grams,
            self.config.payload_mass_grams,
        ) || !same_bits(fleet.system.battery_voltage, self.config.battery_voltage)
        {
            return Err(DesignOptError::InvalidInput(
                "fleet physical configuration must equal the model configuration".into(),
            ));
        }
        let started = Instant::now();
        let system = self.evaluate(designs)?;
        fleet_result(designs, fleet, system, started)
    }

    /// Return the catalogue score of every row of one component block, reusing scores of repeated blocks.
    ///
    /// A row equal to the previous row copies its score. The first row copies the remembered score when it
    /// equals the last block of the previous call. The other rows are classified together, in row order.
    /// Then the last row's block and score become the remembered block of this component.
    fn component_scores(
        &mut self,
        component: QuadrotorComponent,
        block: ArrayView2<'_, f64>,
    ) -> Result<Array1<f64>> {
        // Indexed comparisons stop at the first differing coordinate, so distinct rows cost little.
        let width = block.ncols();
        let same_as_previous_row = |row: usize| {
            (0..width)
                .all(|column| block[[row, column]].to_bits() == block[[row - 1, column]].to_bits())
        };
        let same_as_block = |row: usize, previous: &Array1<f64>| {
            (0..width).all(|column| block[[row, column]].to_bits() == previous[column].to_bits())
        };
        let last = &mut self.last_blocks[component.output_column()];
        let rows = block.nrows();
        let mut scores = Array1::zeros(rows);
        // Rows that need a classification, and rows that copy the score of the previous row.
        let mut classified_rows = Vec::new();
        let mut copies_previous = vec![false; rows];
        for (row, copies) in copies_previous.iter_mut().enumerate() {
            if row > 0 && same_as_previous_row(row) {
                *copies = true;
            } else if let Some((previous, score)) = last.as_ref()
                && row == 0
                && same_as_block(0, previous)
            {
                scores[0] = *score;
            } else {
                classified_rows.push(row);
            }
        }
        let hull = self.catalogues.hull(component);
        let tolerance = self.options.catalogue_tolerance;
        if classified_rows.len() == rows {
            // No block repeats: classify the whole block and keep its scores without copies.
            scores = hull.classify(block, tolerance)?.score;
        } else if !classified_rows.is_empty() {
            let classification =
                hull.classify(block.select(Axis(0), &classified_rows).view(), tolerance)?;
            for (&row, &score) in classified_rows.iter().zip(&classification.score) {
                scores[row] = score;
            }
        }
        for row in 1..rows {
            if copies_previous[row] {
                scores[row] = scores[row - 1];
            }
        }
        if rows > 0 {
            *last = Some((block.row(rows - 1).to_owned(), scores[rows - 1]));
        }
        Ok(scores)
    }
}

/// Return the one-row reference design of the quadrotor example in the 13-variable units of
/// [`quadrotor_uav_model_with_options`].
/// This is a mathematical example, not catalogue or procurement evidence.
pub fn reference_quadrotor_design() -> Array2<f64> {
    ndarray::array![[
        2600.0, 48.0, 28.0, 5.0, 120.0, 60.0, 27.0, 2600.0, 210.0, 250.0, 5.0, 3.0, 20.0
    ]]
}

/// Validate finite positive sample rows of the specified component or system width, allowing zero rows.
pub(crate) fn validate_samples(
    designs: ArrayView2<'_, f64>,
    columns: usize,
    name: &str,
) -> Result<()> {
    if designs.ncols() != columns
        || designs
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} requires {columns} columns of positive finite values"
        )));
    }
    Ok(())
}

/// Apply a scalar empirical fit to each positive finite value of the one property that sets the cost.
/// Return one positive finite cost per value, including an empty vector for a valid empty batch.
fn component_cost(
    values: ArrayView1<'_, f64>,
    name: &str,
    formula: impl Fn(f64) -> f64,
) -> Result<Array1<f64>> {
    if values
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} requires positive finite values"
        )));
    }
    let mut costs = Array1::zeros(values.len());
    for (sample, value) in values.iter().copied().enumerate() {
        let cost = formula(value);
        // Apply the `positive_finite` domain test first. Format the row label only for an error.
        if !cost.is_finite() || cost <= 0.0 {
            positive_finite(cost, &format!("{name} cost at row {sample}"))?;
        }
        costs[sample] = cost;
    }
    Ok(costs)
}

/// Return one strictly positive finite derived physical value or a named numerical range error.
fn positive_finite(value: f64, name: &str) -> Result<f64> {
    if !value.is_finite() || value <= 0.0 {
        return Err(DesignOptError::Numerical(format!(
            "{name} is outside the positive floating-point range"
        )));
    }
    Ok(value)
}
