//! Fixed-grid explicit Runge-Kutta integration of ordinary differential equations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use serde::{Deserialize, Serialize};

use crate::{DesignOptError, Result};

/// The coefficient table (Butcher tableau) of an explicit Runge-Kutta method.
///
/// Stage `i` evaluates the derivative at time `t + nodes[i] * h` and state
/// `y + h * sum_j coefficients[i, j] * k_j`; the step adds `h * sum_i weights[i] * k_i`. In an explicit method,
/// each stage uses only earlier stage derivatives, so no implicit equation must be solved.
#[derive(Debug, Clone, Serialize)]
pub struct RungeKuttaTableau {
    coefficients: Array2<f64>,
    weights: Array1<f64>,
    nodes: Array1<f64>,
}

impl RungeKuttaTableau {
    /// Check and store a tableau of `s` stages: an `s` by `s` coefficient matrix, `s` weights, and `s` nodes.
    ///
    /// The checks establish explicitness and consistency (first order). They do not establish a higher order.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for no stage, mismatched sizes, a nonfinite entry, a coefficient on or
    /// above the diagonal, a row sum that differs from its node by more than `1e-12 * max(|node|, 1)`, or weights
    /// whose sum differs from one by more than `1e-12`.
    pub fn new(
        coefficients: Array2<f64>,
        weights: Array1<f64>,
        nodes: Array1<f64>,
    ) -> Result<Self> {
        let stages = weights.len();
        if stages == 0
            || coefficients.dim() != (stages, stages)
            || nodes.len() != stages
            || coefficients
                .iter()
                .chain(weights.iter())
                .chain(nodes.iter())
                .any(|value| !value.is_finite())
        {
            return Err(DesignOptError::InvalidInput(
                "Runge-Kutta tableau requires finite, nonempty, consistent dimensions".into(),
            ));
        }
        for row in 0..stages {
            if (row..stages).any(|column| coefficients[(row, column)] != 0.0) {
                return Err(DesignOptError::InvalidInput(
                    "explicit Runge-Kutta coefficients must be strictly lower triangular".into(),
                ));
            }
            let sum: f64 = coefficients.row(row).iter().sum();
            if !sum.is_finite() || (sum - nodes[row]).abs() > 1e-12 * nodes[row].abs().max(1.0) {
                return Err(DesignOptError::InvalidInput(
                    "Runge-Kutta stage row sums must equal time nodes".into(),
                ));
            }
        }
        let weight_sum = weights.sum();
        if !weight_sum.is_finite() || (weight_sum - 1.0).abs() > 1e-12 {
            return Err(DesignOptError::InvalidInput(
                "Runge-Kutta final weights must sum to one".into(),
            ));
        }
        Ok(Self {
            coefficients,
            weights,
            nodes,
        })
    }

    /// Return the number of stages: derivative calls per time interval.
    pub fn stages(&self) -> usize {
        self.weights.len()
    }

    /// Return the strictly lower triangular stage coefficient matrix.
    pub fn coefficients(&self) -> &Array2<f64> {
        &self.coefficients
    }

    /// Return the final stage weights, which sum to one.
    pub fn weights(&self) -> &Array1<f64> {
        &self.weights
    }

    /// Return the stage time fractions relative to each integration interval.
    pub fn nodes(&self) -> &Array1<f64> {
        &self.nodes
    }
}

/// Built-in explicit Runge-Kutta methods. The stated orders hold for smooth equations on a fine enough grid.
///
/// Default: [`ForwardEuler`](Self::ForwardEuler).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RungeKuttaMethod {
    /// First-order forward Euler.
    #[default]
    #[serde(rename = "ForwardEuler")]
    ForwardEuler,
    /// Second-order explicit trapezoidal method.
    #[serde(rename = "HeunMethod")]
    Heun,
    /// Second-order explicit midpoint method.
    #[serde(rename = "MidpointRule")]
    Midpoint,
    /// Third-order Kutta method.
    #[serde(rename = "3rdOrder")]
    ThirdOrder,
    /// Classical fourth-order method.
    #[serde(rename = "4thOrder")]
    FourthOrder,
    /// Fourth-order three-eighths method.
    #[serde(rename = "3/8Rule")]
    ThreeEighths,
    /// Fixed-step fifth-order Dormand-Prince. No adaptive error control is applied.
    #[serde(rename = "DormandPrince5Fixed")]
    DormandPrince5,
}

impl RungeKuttaMethod {
    /// Return the finite coefficient table for the selected built-in method.
    pub fn tableau(self) -> RungeKuttaTableau {
        let (coefficients, weights, nodes) = match self {
            Self::ForwardEuler => (array![[0.0]], array![1.0], array![0.0]),
            Self::Heun => (
                array![[0.0, 0.0], [1.0, 0.0]],
                array![0.5, 0.5],
                array![0.0, 1.0],
            ),
            Self::Midpoint => (
                array![[0.0, 0.0], [0.5, 0.0]],
                array![0.0, 1.0],
                array![0.0, 0.5],
            ),
            Self::ThirdOrder => (
                array![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [-1.0, 2.0, 0.0]],
                array![1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0],
                array![0.0, 0.5, 1.0],
            ),
            Self::FourthOrder => (
                array![
                    [0.0, 0.0, 0.0, 0.0],
                    [0.5, 0.0, 0.0, 0.0],
                    [0.0, 0.5, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0]
                ],
                array![1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0],
                array![0.0, 0.5, 0.5, 1.0],
            ),
            Self::ThreeEighths => (
                array![
                    [0.0, 0.0, 0.0, 0.0],
                    [1.0 / 3.0, 0.0, 0.0, 0.0],
                    [-1.0 / 3.0, 1.0, 0.0, 0.0],
                    [1.0, -1.0, 1.0, 0.0]
                ],
                array![1.0 / 8.0, 3.0 / 8.0, 3.0 / 8.0, 1.0 / 8.0],
                array![0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
            ),
            Self::DormandPrince5 => (
                array![
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0],
                    [
                        19372.0 / 6561.0,
                        -25360.0 / 2187.0,
                        64448.0 / 6561.0,
                        -212.0 / 729.0,
                        0.0,
                        0.0,
                        0.0
                    ],
                    [
                        9017.0 / 3168.0,
                        -355.0 / 33.0,
                        46732.0 / 5247.0,
                        49.0 / 176.0,
                        -5103.0 / 18656.0,
                        0.0,
                        0.0
                    ],
                    [
                        35.0 / 384.0,
                        0.0,
                        500.0 / 1113.0,
                        125.0 / 192.0,
                        -2187.0 / 6784.0,
                        11.0 / 84.0,
                        0.0
                    ]
                ],
                array![
                    35.0 / 384.0,
                    0.0,
                    500.0 / 1113.0,
                    125.0 / 192.0,
                    -2187.0 / 6784.0,
                    11.0 / 84.0,
                    0.0
                ],
                array![0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0],
            ),
        };
        RungeKuttaTableau {
            coefficients,
            weights,
            nodes,
        }
    }
}

/// Options of [`integrate_ode_runge_kutta`]. The time grid is the caller's; no option refines it.
#[derive(Debug, Clone, Default, Serialize)]
pub struct IntegrationOptions {
    /// Built-in method. Default: [`RungeKuttaMethod::ForwardEuler`].
    pub method: RungeKuttaMethod,
    /// Custom tableau, which replaces `method`. Default: `None`.
    pub tableau: Option<RungeKuttaTableau>,
    /// Keep every stage state and derivative in [`IntegrationResult::history`]. Default: `false`.
    pub retain_stage_history: bool,
}

/// One evaluated stage of the integration.
#[derive(Debug, Clone, Serialize)]
pub struct IntegrationStage {
    /// Zero-based interval index in the supplied time grid.
    pub interval: usize,
    /// Zero-based stage index in the tableau.
    pub stage: usize,
    /// Physical time at the stage.
    pub time: f64,
    /// Full coupled state at the stage.
    pub state: Array1<f64>,
    /// Derivative that the callback returned.
    pub derivative: Array1<f64>,
}

/// Result of the integration: the state at every requested time, with work counts.
#[derive(Debug, Clone, Serialize)]
pub struct IntegrationResult {
    /// The requested time points, including the initial time.
    pub times: Array1<f64>,
    /// State rows corresponding to `times`, with one state coordinate per column.
    pub states: Array2<f64>,
    /// Number of derivative calls: `stages * (n_times - 1)`.
    pub evaluations: usize,
    /// Number of extra model calls for auxiliary outputs. An output reused from the first stage of an interval
    /// needs no extra call and is not counted.
    pub output_evaluations: usize,
    /// Auxiliary outputs, one row per requested time, when they were evaluated; otherwise `None`.
    pub outputs: Option<Array2<f64>>,
    /// Total execution time in seconds.
    pub elapsed_seconds: f64,
    /// Every stage, with [`IntegrationOptions::retain_stage_history`]; otherwise `None`.
    pub history: Option<Vec<IntegrationStage>>,
}

/// Integrate the ordinary differential equation `y' = f(y, u, t)` over the requested times.
///
/// Each interval between two requested times takes one explicit Runge-Kutta step of the tableau in `options`.
/// No error estimate adjusts the grid, so accuracy and stability depend on the spacing of the requested times.
/// The work is exactly `stages * (n_times - 1)` derivative calls. A single time returns the initial state
/// without a call.
///
/// Inputs: `ode` receives `(state, input, time)` and returns a finite derivative of the state length.
/// `times` is finite and strictly increasing, and `initial_state` is finite and nonempty. `external_input`, when
/// given, has one finite row per time and any number of columns; every stage of an interval receives the row of
/// the interval start. Without inputs, `ode` receives an empty vector.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`] for invalid times, state, or inputs.
/// - [`DesignOptError::Evaluation`] when a derivative has another length or a nonfinite value.
/// - [`DesignOptError::Numerical`] when an interval, a stage state, or a new state is not finite.
/// - Errors of `ode` propagate.
pub fn integrate_ode_runge_kutta<F>(
    ode: &mut F,
    times: ArrayView1<'_, f64>,
    initial_state: ArrayView1<'_, f64>,
    external_input: Option<ArrayView2<'_, f64>>,
    options: &IntegrationOptions,
) -> Result<IntegrationResult>
where
    F: for<'a, 'b> FnMut(ArrayView1<'a, f64>, ArrayView1<'b, f64>, f64) -> Result<Array1<f64>>,
{
    let mut stage_model = |state: ArrayView1<'_, f64>, input: ArrayView1<'_, f64>, time: f64| {
        Ok(OdeEvaluation {
            derivative: ode(state, input, time)?,
            output: None,
        })
    };
    let (result, _) = integrate_stages(
        &mut stage_model,
        times,
        initial_state,
        external_input,
        options,
    )?;
    Ok(result)
}

/// Auxiliary output that the first stage of one interval returned at the stored start point of that interval.
/// `None` means that the first stage did not evaluate exactly that point, so the output cannot be reused.
/// `Some(None)` means that the model returned no auxiliary vector there.
type StartOutput = Option<Option<Array1<f64>>>;

/// Run the fixed-grid explicit Runge-Kutta steps of `integrate_ode_runge_kutta` with an `OdeEvaluation` model.
///
/// Inputs and checks are those of `integrate_ode_runge_kutta`. The model returns the derivative and an
/// optional auxiliary output for each stage. Return the integration result without outputs, and one
/// `StartOutput` per interval.
///
/// The first stage of an interval has no earlier stages, so its state is the stored interval state and its
/// input row is the interval row. When its computed time also has the bits of the stored interval time,
/// the first stage evaluated exactly the stored point. Its output is then kept for reuse. A first time
/// node other than zero, or a start time of negative zero (whose stage time becomes positive zero), keeps nothing.
fn integrate_stages<F>(
    ode: &mut F,
    times: ArrayView1<'_, f64>,
    initial_state: ArrayView1<'_, f64>,
    external_input: Option<ArrayView2<'_, f64>>,
    options: &IntegrationOptions,
) -> Result<(IntegrationResult, Vec<StartOutput>)>
where
    F: for<'a, 'b> FnMut(ArrayView1<'a, f64>, ArrayView1<'b, f64>, f64) -> Result<OdeEvaluation>,
{
    if times.is_empty()
        || initial_state.is_empty()
        || times
            .iter()
            .chain(initial_state.iter())
            .any(|value| !value.is_finite())
        || times.iter().zip(times.iter().skip(1)).any(|(a, b)| a >= b)
    {
        return Err(DesignOptError::InvalidInput(
            "integration requires increasing finite times and a nonempty finite initial state"
                .into(),
        ));
    }
    if let Some(input) = external_input
        && (input.nrows() != times.len() || input.iter().any(|value| !value.is_finite()))
    {
        return Err(DesignOptError::InvalidInput(
            "external inputs require finite values and one row per requested time".into(),
        ));
    }
    let started = Instant::now();
    let built_in = options.method.tableau();
    let tableau = options.tableau.as_ref().unwrap_or(&built_in);
    let mut states = Array2::zeros((times.len(), initial_state.len()));
    states.row_mut(0).assign(&initial_state);
    let mut derivatives = Array2::<f64>::zeros((tableau.stages(), initial_state.len()));
    let empty_input = Array1::<f64>::zeros(0);
    let mut evaluations = 0usize;
    let mut history = options.retain_stage_history.then(Vec::new);
    let mut start_outputs: Vec<StartOutput> = vec![None; times.len() - 1];
    for interval in 0..times.len() - 1 {
        let step = times[interval + 1] - times[interval];
        if !step.is_finite() {
            return Err(DesignOptError::Numerical(
                "time interval exceeds the finite numerical range".into(),
            ));
        }
        let base = states.row(interval).to_owned();
        let input = external_input
            .as_ref()
            .map_or(empty_input.view(), |values| values.row(interval));
        for stage in 0..tableau.stages() {
            let mut state = base.clone();
            for earlier in 0..stage {
                let scale = step * tableau.coefficients[(stage, earlier)];
                for coordinate in 0..state.len() {
                    state[coordinate] += scale * derivatives[(earlier, coordinate)];
                }
            }
            let fraction = tableau.nodes[stage];
            let time = times[interval] * (1.0 - fraction) + times[interval + 1] * fraction;
            if !time.is_finite() || state.iter().any(|value| !value.is_finite()) {
                return Err(DesignOptError::Numerical(
                    "Runge-Kutta stage state or time is not finite".into(),
                ));
            }
            let OdeEvaluation { derivative, output } = ode(state.view(), input, time)?;
            evaluations += 1;
            if derivative.len() != initial_state.len()
                || derivative.iter().any(|value| !value.is_finite())
            {
                return Err(DesignOptError::Evaluation(
                    "ODE derivative must be finite and match the state dimension".into(),
                ));
            }
            // Keep the output of an exact evaluation at the stored interval start for later reuse.
            if stage == 0 && time.to_bits() == times[interval].to_bits() {
                start_outputs[interval] = Some(output);
            }
            derivatives.row_mut(stage).assign(&derivative);
            if let Some(history) = &mut history {
                history.push(IntegrationStage {
                    interval,
                    stage,
                    time,
                    state,
                    derivative,
                });
            }
        }
        let mut next = base;
        for stage in 0..tableau.stages() {
            let scale = step * tableau.weights[stage];
            for coordinate in 0..next.len() {
                next[coordinate] += scale * derivatives[(stage, coordinate)];
            }
        }
        if next.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Numerical(
                "integrated state is not representable as finite values".into(),
            ));
        }
        states.row_mut(interval + 1).assign(&next);
    }
    let result = IntegrationResult {
        times: times.to_owned(),
        states,
        evaluations,
        output_evaluations: 0,
        outputs: None,
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history,
    };
    Ok((result, start_outputs))
}

/// An ordinary differential equation derivative and an optional auxiliary output vector.
#[derive(Debug, Clone, Serialize)]
pub struct OdeEvaluation {
    derivative: Array1<f64>,
    output: Option<Array1<f64>>,
}

impl OdeEvaluation {
    /// Combine a finite derivative and an optional finite auxiliary vector.
    ///
    /// The integrator checks the derivative length and the auxiliary width.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::Evaluation`] for a nonfinite value.
    pub fn new(derivative: Array1<f64>, output: Option<Array1<f64>>) -> Result<Self> {
        if derivative.iter().any(|value| !value.is_finite())
            || output
                .as_ref()
                .is_some_and(|values| values.iter().any(|value| !value.is_finite()))
        {
            return Err(DesignOptError::Evaluation(
                "ODE derivative and auxiliary outputs must be finite".into(),
            ));
        }
        Ok(Self { derivative, output })
    }

    /// Return the finite derivative vector without copying it.
    pub fn derivative(&self) -> &Array1<f64> {
        &self.derivative
    }

    /// Return the optional finite auxiliary vector without copying it.
    pub fn output(&self) -> Option<&Array1<f64>> {
        self.output.as_ref()
    }
}

/// When [`integrate_ode_runge_kutta_with_outputs`] evaluates auxiliary outputs. Default: [`Auto`](Self::Auto).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AuxiliaryOutputPolicy {
    /// With more than one time, evaluate outputs if the model returns one at the first time; otherwise return
    /// no outputs. A single time returns no outputs.
    #[default]
    Auto,
    /// Require an output at every time, also for a single time.
    Required,
    /// Evaluate no outputs and make no extra model call.
    Disabled,
}

/// Integrate as [`integrate_ode_runge_kutta`] does, and evaluate auxiliary model outputs at the requested times.
///
/// The model returns an [`OdeEvaluation`]: the derivative and an optional auxiliary vector. Output row `k` is the
/// model output at the stored state, the time `times[k]`, and input row `k`. That input row can differ from the
/// row held during the preceding interval.
///
/// The first stage of interval `k` evaluates the model at stored row `k` when the first tableau node is zero
/// (true for every built-in method) and the stage time has the bits of `times[k]`. Its output is then reused, so
/// only the last row and rows whose first stage evaluated another point need an extra call. For `n` times and
/// `s` stages, the model calls drop from `s*(n-1) + n` to `s*(n-1) + 1`. A deterministic model gives the same
/// outputs either way; a stateful model sees fewer calls.
///
/// # Errors
///
/// - The errors of [`integrate_ode_runge_kutta`]. They take priority: the outputs are checked in row order after
///   the integration.
/// - [`DesignOptError::Evaluation`] when an output is missing where `output_policy` requires one, or its width
///   changes.
pub fn integrate_ode_runge_kutta_with_outputs<F>(
    ode: &mut F,
    times: ArrayView1<'_, f64>,
    initial_state: ArrayView1<'_, f64>,
    external_input: Option<ArrayView2<'_, f64>>,
    options: &IntegrationOptions,
    output_policy: AuxiliaryOutputPolicy,
) -> Result<IntegrationResult>
where
    F: for<'a, 'b> FnMut(ArrayView1<'a, f64>, ArrayView1<'b, f64>, f64) -> Result<OdeEvaluation>,
{
    let (mut result, start_outputs) =
        integrate_stages(ode, times, initial_state, external_input, options)?;
    if output_policy == AuxiliaryOutputPolicy::Disabled
        || (output_policy == AuxiliaryOutputPolicy::Auto && times.len() == 1)
    {
        return Ok(result);
    }
    let started = Instant::now();
    let empty_input = Array1::<f64>::zeros(0);
    let mut values = Vec::new();
    let mut width = None;
    let mut start_outputs = start_outputs.into_iter();
    for row in 0..result.times.len() {
        // Reuse the first-stage output at this stored point, or evaluate the model there now.
        let output = match start_outputs.next().flatten() {
            Some(output) => output,
            None => {
                let input = external_input
                    .as_ref()
                    .map_or(empty_input.view(), |inputs| inputs.row(row));
                let evaluation = ode(result.states.row(row), input, result.times[row])?;
                result.output_evaluations += 1;
                evaluation.output
            }
        };
        let Some(output) = output else {
            if row == 0 && output_policy == AuxiliaryOutputPolicy::Auto {
                result.elapsed_seconds += started.elapsed().as_secs_f64();
                return Ok(result);
            }
            return Err(DesignOptError::Evaluation(
                "ODE auxiliary outputs must be returned consistently when requested".into(),
            ));
        };
        if width.is_some_and(|width| width != output.len()) {
            return Err(DesignOptError::Evaluation(
                "ODE auxiliary output width must remain constant".into(),
            ));
        }
        width = Some(output.len());
        values.extend(output.iter().copied());
    }
    result.outputs = Some(
        Array2::from_shape_vec((result.times.len(), width.unwrap_or(0)), values)
            .map_err(|error| DesignOptError::Numerical(error.to_string()))?,
    );
    result.elapsed_seconds += started.elapsed().as_secs_f64();
    Ok(result)
}
