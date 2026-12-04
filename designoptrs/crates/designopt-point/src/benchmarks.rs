//! Mathematical optimization benchmarks and a registry of named benchmark studies.
//!
//! Each benchmark function takes a matrix of finite designs, one per row, and returns one value
//! per row (or one row of response columns for the vector benchmarks). The formulas accept
//! coordinates outside their usual search boxes; no function clips its input. A search box stated
//! in a function doc only qualifies the reference minimum. The reference minima are published or
//! attained values, rounded as shown; they are not solver certificates.
//!
//! [`BENCHMARK_REGISTRY`] holds named studies ([`BenchmarkDefinition`]): a function, its search
//! bounds, desired response limits, and the role of each coordinate. [`get_benchmark`] finds a
//! study by key.
//!
//! # Errors
//!
//! Every benchmark function returns [`DesignOptError::InvalidInput`] for a nonfinite design
//! coordinate or a coordinate count outside its stated dimension, and
//! [`DesignOptError::Numerical`] when an output is not a finite `f64`. A function doc states only
//! the errors that differ.
//!
//! # Examples
//!
//! ```
//! use designopt_point::benchmarks::{get_benchmark, sphere};
//! use ndarray::array;
//!
//! let values = sphere(array![[0.0, 0.0], [1.0, 2.0]].view())?;
//! assert_eq!(values.to_vec(), vec![0.0, 5.0]);
//!
//! let study = get_benchmark("Ackley-2")?;
//! let responses = study.function.evaluate(array![[0.0, 0.0]].view())?;
//! assert_eq!(responses.dim(), (1, 1));
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::{E, PI, TAU};
use std::sync::LazyLock;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

/// Evaluate the sphere function sum(x_i^2) for rows with at least one coordinate.
///
/// The global minimum is zero at the origin.
pub fn sphere(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 1, |x| x.iter().map(|x| x * x).sum())
}

/// Evaluate the Rosenbrock adjacent-coordinate valley for finite rows with at least two coordinates.
/// Return sum(100*(x_i^2-x_(i+1))^2+(x_i-1)^2). The global minimum is zero at all ones.
/// Adjacent squared residuals couple coordinates and create the curved valley.
pub fn rosenbrock(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 2, |x| {
        (0..x.len() - 1)
            .map(|i| 100.0 * (x[i] * x[i] - x[i + 1]).powi(2) + (x[i] - 1.0).powi(2))
            .sum()
    })
}

/// Evaluate the Rastrigin quadratic plus periodic cosine terms for finite real rows.
/// Return one scalar per row, with global minimum zero at the origin in every positive dimension.
/// Each term x_i^2 + 10*(1-cos(2*pi*x_i)) is nonnegative.
pub fn rastrigin(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 1, |x| {
        x.iter()
            .map(|x| x * x + 10.0 * (1.0 - (TAU * x).cos()))
            .sum()
    })
}

/// Evaluate Ackley's radial exponential and periodic mean-cosine objective for finite real rows.
/// Return one scalar per row. The global minimum is zero at the origin, up to rounding.
/// The mean terms make the formula valid for every positive coordinate count.
pub fn ackley(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    ackley_with_parameters(points, &AckleyParameters::default())
}

/// Finite coefficients of Ackley's radial funnel and cosine modulation.
///
/// Other values change the landscape. The registry output limits hold only for the defaults.
#[derive(Clone, Copy, Debug)]
pub struct AckleyParameters {
    /// Finite radial amplitude. Default: `20`.
    pub a: f64,
    /// Finite radial decay; negative values are permitted. Default: `0.2`.
    pub b: f64,
    /// Finite cosine frequency. Default: `2*pi`.
    pub c: f64,
}

impl Default for AckleyParameters {
    /// Return the published Ackley coefficients (20, 0.2, 2*pi).
    fn default() -> Self {
        Self {
            a: 20.0,
            b: 0.2,
            c: TAU,
        }
    }
}

/// Evaluate Ackley with custom coefficients for rows with at least one coordinate.
///
/// The formula is -a*exp(-b*rms(x))-exp(mean(cos(c*x)))+a+e. The root mean square uses a scaled
/// norm, so large coordinates do not overflow when squared.
///
/// # Errors
///
/// Also returns [`DesignOptError::InvalidInput`] for a nonfinite coefficient.
pub fn ackley_with_parameters(
    points: ArrayView2<'_, f64>,
    parameters: &AckleyParameters,
) -> Result<Array1<f64>> {
    finite_parameters(&[
        ("a", parameters.a),
        ("b", parameters.b),
        ("c", parameters.c),
    ])?;
    rows(points, None, 1, |x| {
        let norm = x.iter().fold(0.0f64, |norm, &x| norm.hypot(x)) / (x.len() as f64).sqrt();
        let cosine = x.iter().map(|x| (parameters.c * x).cos()).sum::<f64>() / x.len() as f64;
        -parameters.a * (-parameters.b * norm).exp() - cosine.exp() + parameters.a + E
    })
}

/// Evaluate the Griewank scaled quadratic minus coupled cosine product for finite real rows.
/// Return one scalar per row. The global minimum is zero at the origin in every positive dimension.
pub fn griewank(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 1, |x| {
        1.0 + x.iter().map(|x| (x / 4000.0) * x).sum::<f64>()
            - x.iter()
                .enumerate()
                .map(|(i, x)| (x / ((i + 1) as f64).sqrt()).cos())
                .product::<f64>()
    })
}

/// Evaluate 418.9829*d - sum(x_i*sin(sqrt(abs(x_i)))) for finite real rows.
/// Return one scalar per row. On `[-500,500]^d`, the minimum is approximately 0.0000127*d
/// at x_i approximately 420.968746. The nonzero offset comes from the rounded constant 418.9829.
/// The unrestricted function has no finite global lower bound.
pub fn schwefel(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 1, |x| {
        418.9829 * x.len() as f64 - x.iter().map(|x| x * x.abs().sqrt().sin()).sum::<f64>()
    })
}

/// Evaluate the Levy sine-weighted transformed-coordinate objective for finite real rows.
/// Return one scalar per row. The global minimum is zero at all ones, up to rounding.
/// Use w_i=1+(x_i-1)/4, with distinct first, interior, and last penalties.
pub fn levy(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 1, |x| {
        let w: Vec<f64> = x.iter().map(|x| 1.0 + (x - 1.0) / 4.0).collect();
        (PI * w[0]).sin().powi(2)
            + (0..w.len() - 1)
                .map(|i| (w[i] - 1.0).powi(2) * (1.0 + 10.0 * (PI * w[i] + 1.0).sin().powi(2)))
                .sum::<f64>()
            + (w[w.len() - 1] - 1.0).powi(2) * (1.0 + (TAU * w[w.len() - 1]).sin().powi(2))
    })
}

/// Evaluate Michalewicz valleys for finite real rows and a positive integer steepness.
/// Return -sum(sin(x_i)*sin(i*x_i^2/pi)^(2*steepness)), with one-based i.
/// On `[0,pi]^2` with steepness ten, the minimum is approximately -1.80130341 near (2.202906,1.570796).
/// No general closed-form minimum is known. Integer steepness keeps negative sine powers real.
pub fn michalewicz(points: ArrayView2<'_, f64>, steepness: u32) -> Result<Array1<f64>> {
    if steepness == 0 || steepness > i32::MAX as u32 / 2 {
        return Err(DesignOptError::InvalidInput(
            "steepness must be a positive integer with representable double exponent".into(),
        ));
    }
    rows(points, None, 1, |x| {
        -x.iter()
            .enumerate()
            .map(|(i, x)| {
                x.sin()
                    * ((i + 1) as f64 * x * x / PI)
                        .sin()
                        .powi((2 * steepness) as i32)
            })
            .sum::<f64>()
    })
}

/// Evaluate Michalewicz with a finite real steepness, including zero or negative values.
///
/// The exponent is 2*steepness.
///
/// # Errors
///
/// Also returns [`DesignOptError::InvalidInput`] when the steepness or its double is not finite,
/// and [`DesignOptError::Numerical`] when a negative base meets a fractional exponent (no real
/// value) or a zero base meets a negative exponent.
pub fn michalewicz_with_steepness(
    points: ArrayView2<'_, f64>,
    steepness: f64,
) -> Result<Array1<f64>> {
    if !steepness.is_finite() || !(2.0 * steepness).is_finite() {
        return Err(DesignOptError::InvalidInput(
            "steepness and its doubled exponent must be finite".into(),
        ));
    }
    rows(points, None, 1, |x| {
        -x.iter()
            .enumerate()
            .map(|(i, x)| x.sin() * (((i + 1) as f64 * x * x / PI).sin()).powf(2.0 * steepness))
            .sum::<f64>()
    })
}

/// Evaluate the Styblinski-Tang quartic 0.5*sum(x_i^4-16*x_i^2+5*x_i) for finite rows.
/// Return one scalar per row. The global minimum is approximately -39.1661657*d at all -2.903534.
/// Each coordinate has an asymmetric double well.
pub fn styblinski_tang(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 1, |x| {
        0.5 * x
            .iter()
            .map(|x| x.powi(4) - 16.0 * x * x + 5.0 * x)
            .sum::<f64>()
    })
}

/// Evaluate sum(i*x_i^2), using one-based coordinate indices, for finite real rows.
/// Return one scalar per row. Positive weights give the global minimum zero at the origin.
pub fn sum_squares(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 1, |x| {
        x.iter()
            .enumerate()
            .map(|(i, x)| (i + 1) as f64 * x * x)
            .sum()
    })
}

/// Evaluate sum(abs(x_i)^(i+1)), using one-based coordinate indices, for finite real rows.
/// Return one scalar per row. Nonnegative powers give the global minimum zero at the origin.
pub fn sum_of_different_powers(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 1, |x| {
        x.iter()
            .enumerate()
            .map(|(i, x)| x.abs().powf((i + 2) as f64))
            .sum()
    })
}

/// Evaluate sum((d-i+1)*x_i^2), using one-based indices, for finite real rows.
/// Return one scalar per row. This equals the sum of cumulative squared-coordinate sums.
/// Its global minimum is zero at the origin. The formula is diagonal (no rotation) despite its
/// name.
pub fn rotated_hyper_ellipsoid(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 1, |x| {
        x.iter()
            .enumerate()
            .map(|(i, value)| (x.len() - i) as f64 * value * value)
            .sum()
    })
}

/// Evaluate Dixon-Price adjacent-coordinate squared residuals for finite real rows.
/// Return (x_1-1)^2+sum(i*(2*x_i^2-x_(i-1))^2), with one-based i from two.
/// The global minimum is zero at x_i=2^(-(2^i-2)/2^i). The last coordinate may also be negative.
pub fn dixon_price(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 1, |x| {
        (x[0] - 1.0).powi(2)
            + (1..x.len())
                .map(|i| (i + 1) as f64 * (2.0 * x[i] * x[i] - x[i - 1]).powi(2))
                .sum::<f64>()
    })
}

/// Evaluate Zakharov's quadratic plus squared and fourth-power weighted sums for finite rows.
/// Return one scalar per row. All terms are nonnegative; the global minimum is zero at the origin.
pub fn zakharov(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 1, |x| {
        let weighted = x
            .iter()
            .enumerate()
            .map(|(i, x)| 0.5 * (i + 1) as f64 * x)
            .sum::<f64>();
        x.iter().map(|x| x * x).sum::<f64>() + weighted.powi(2) + weighted.powi(4)
    })
}

/// Evaluate Trid's coupled quadratic for finite real rows of positive dimension d.
/// Return sum((x_i-1)^2)-sum(x_i*x_(i-1)). The global minimum is -d*(d+4)*(d-1)/6
/// at x_i=i*(d+1-i), with one-based i. The positive-definite quadratic has this unique minimum.
pub fn trid(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, None, 1, |x| {
        x.iter().map(|x| (x - 1.0).powi(2)).sum::<f64>()
            - (1..x.len()).map(|i| x[i] * x[i - 1]).sum::<f64>()
    })
}

/// Evaluate Powell's singular quartic for finite rows with a positive coordinate count divisible by four.
/// Return a scalar sum of squared and fourth-power residuals. The global minimum is zero at the origin.
/// Flat quartic terms make the Hessian singular at that minimum.
pub fn powell(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    if !points.ncols().is_multiple_of(4) {
        return Err(DesignOptError::InvalidInput(
            "powell requires a dimension divisible by four".into(),
        ));
    }
    rows(points, None, 4, |x| {
        (0..x.len())
            .step_by(4)
            .map(|i| {
                (x[i] + 10.0 * x[i + 1]).powi(2)
                    + 5.0 * (x[i + 2] - x[i + 3]).powi(2)
                    + (x[i + 1] - 2.0 * x[i + 2]).powi(4)
                    + 10.0 * (x[i] - x[i + 3]).powi(4)
            })
            .sum()
    })
}

/// Evaluate Beale's three squared residuals for finite real two-coordinate rows.
/// Return one nonnegative scalar per row. The global minimum is zero at (3,0.5).
pub fn beale(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        (1.5 - x[0] + x[0] * x[1]).powi(2)
            + (2.25 - x[0] + x[0] * x[1].powi(2)).powi(2)
            + (2.625 - x[0] + x[0] * x[1].powi(3)).powi(2)
    })
}

/// Evaluate Booth's quadratic for finite real two-coordinate rows.
/// Return (x+2*y-7)^2+(2*x+y-5)^2. Its global minimum is zero at (1,3).
pub fn booth(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        (x[0] + 2.0 * x[1] - 7.0).powi(2) + (2.0 * x[0] + x[1] - 5.0).powi(2)
    })
}

/// Evaluate Matyas's coupled quadratic for finite real two-coordinate rows.
/// Return 0.26*(x^2+y^2)-0.48*x*y. Its global minimum is zero at the origin.
pub fn matyas(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        0.26 * (x[0] * x[0] + x[1] * x[1]) - 0.48 * x[0] * x[1]
    })
}

/// Evaluate the three-hump camel polynomial for finite real two-coordinate rows.
/// Return 2*x^2-1.05*x^4+x^6/6+x*y+y^2. Its global minimum is zero at the origin.
pub fn three_hump_camel(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        2.0 * x[0].powi(2) - 1.05 * x[0].powi(4) + x[0].powi(6) / 6.0 + x[0] * x[1] + x[1] * x[1]
    })
}

/// Evaluate the six-hump camel polynomial for finite real two-coordinate rows.
/// Return one scalar per row. Global minima approximately -1.03162845 occur near
/// (0.089842,-0.712656) and its negative. The usual search box is `[-3,3]` by `[-2,2]`.
pub fn six_hump_camel(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        (4.0 - 2.1 * x[0] * x[0] + x[0].powi(4) / 3.0) * x[0] * x[0]
            + x[0] * x[1]
            + (-4.0 + 4.0 * x[1] * x[1]) * x[1] * x[1]
    })
}

/// Evaluate Goldstein-Price's product of polynomial factors for finite real two-coordinate rows.
/// Return one scalar per row. The global minimum is three at (0,-1).
pub fn goldstein_price(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        let (a, b) = (x[0], x[1]);
        (1.0 + (a + b + 1.0).powi(2)
            * (19.0 - 14.0 * a + 3.0 * a * a - 14.0 * b + 6.0 * a * b + 3.0 * b * b))
            * (30.0
                + (2.0 * a - 3.0 * b).powi(2)
                    * (18.0 - 32.0 * a + 12.0 * a * a + 48.0 * b - 36.0 * a * b + 27.0 * b * b))
    })
}

/// Evaluate Branin's squared valley plus cosine for finite real two-coordinate rows.
/// Return one scalar per row. On `[-5,10]` by `[0,15]`, the three global minima are
/// approximately 0.397887 at (-pi,12.275), (pi,2.275), and (3*pi,2.475).
pub fn branin(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    branin_with_parameters(points, &BraninParameters::default())
}

/// Finite valley and cosine coefficients of the two-coordinate Branin function.
///
/// The registry minima and output limits hold only for the published defaults.
#[derive(Clone, Copy, Debug)]
pub struct BraninParameters {
    /// Squared-valley weight. Default: `1`.
    pub a: f64,
    /// Quadratic valley coefficient. Default: `5.1/(4*pi^2)`.
    pub b: f64,
    /// Linear valley coefficient. Default: `5/pi`.
    pub c: f64,
    /// Valley shift. Default: `6`.
    pub r: f64,
    /// Cosine weight and additive offset. Default: `10`.
    pub s: f64,
    /// Cosine offset factor. Default: `1/(8*pi)`.
    pub t: f64,
}

impl Default for BraninParameters {
    /// Return the published Branin coefficients.
    fn default() -> Self {
        Self {
            a: 1.0,
            b: 5.1 / (4.0 * PI * PI),
            c: 5.0 / PI,
            r: 6.0,
            s: 10.0,
            t: 1.0 / (8.0 * PI),
        }
    }
}

/// Evaluate Branin with custom coefficients for two-coordinate rows.
///
/// The formula is a*(x1-b*x0^2+c*x0-r)^2+s*(1-t)*cos(x0)+s. The coefficients may have either
/// sign.
///
/// # Errors
///
/// Also returns [`DesignOptError::InvalidInput`] for a nonfinite coefficient.
pub fn branin_with_parameters(
    points: ArrayView2<'_, f64>,
    parameters: &BraninParameters,
) -> Result<Array1<f64>> {
    finite_parameters(&[
        ("a", parameters.a),
        ("b", parameters.b),
        ("c", parameters.c),
        ("r", parameters.r),
        ("s", parameters.s),
        ("t", parameters.t),
    ])?;
    rows(points, Some(2), 2, |x| {
        parameters.a
            * (x[1] - parameters.b * x[0] * x[0] + parameters.c * x[0] - parameters.r).powi(2)
            + parameters.s * (1.0 - parameters.t) * x[0].cos()
            + parameters.s
    })
}

/// Reject nonfinite named benchmark coefficients before formula evaluation. Return no transformed data.
fn finite_parameters(parameters: &[(&str, f64)]) -> Result<()> {
    for &(name, value) in parameters {
        if !value.is_finite() {
            return Err(DesignOptError::InvalidInput(format!(
                "{name} must be a finite real scalar"
            )));
        }
    }
    Ok(())
}

/// Evaluate McCormick's sine and polynomial objective for finite real two-coordinate rows.
/// Return one scalar per row. On `[-1.5,4]` by `[-3,4]`, the minimum is approximately -1.913223
/// near (-0.547198,-1.547198).
pub fn mccormick(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        (x[0] + x[1]).sin() + (x[0] - x[1]).powi(2) - 1.5 * x[0] + 2.5 * x[1] + 1.0
    })
}

/// Evaluate Easom's localized negative cosine well for finite real two-coordinate rows.
/// Return one scalar per row. The global minimum is -1 at (pi,pi).
pub fn easom(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        -x[0].cos() * x[1].cos() * (-((x[0] - PI).powi(2) + (x[1] - PI).powi(2))).exp()
    })
}

/// Evaluate the radial drop-wave objective for finite real two-coordinate rows.
/// Return -(1+cos(12*r))/(0.5*r^2+2). Its global minimum is -1 at the origin.
pub fn drop_wave(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        let r = x[0].hypot(x[1]);
        -(1.0 + (12.0 * r).cos()) / (0.5 * r * r + 2.0)
    })
}

/// Evaluate Holder table's negative oscillatory exponential for finite real two-coordinate rows.
/// Return one scalar per row. On `[-10,10]^2`, minima approximately -19.208503 occur near
/// (plus or minus 8.05502, plus or minus 9.66459). The unrestricted function is unbounded below.
pub fn holder_table(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        -(x[0].sin() * x[1].cos() * (1.0 - x[0].hypot(x[1]) / PI).abs().exp()).abs()
    })
}

/// Evaluate cross-in-tray for finite real two-coordinate rows.
/// Return one scalar per row. On `[-10,10]^2`, minima approximately -2.062612 occur near
/// (plus or minus 1.349407, plus or minus 1.349407).
pub fn cross_in_tray(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        -0.0001
            * ((x[0].sin() * x[1].sin() * (100.0 - x[0].hypot(x[1]) / PI).abs().exp()).abs() + 1.0)
                .powf(0.1)
    })
}

/// Evaluate Schaffer N.2 for finite real two-coordinate rows.
/// Return one scalar per row. Its global minimum is zero at the origin.
pub fn schaffer_2(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        0.5 + ((x[0] * x[0] - x[1] * x[1]).sin().powi(2) - 0.5)
            / (1.0 + 0.001 * (x[0] * x[0] + x[1] * x[1])).powi(2)
    })
}

/// Evaluate Schaffer N.4 for finite real two-coordinate rows.
/// Return one scalar per row. The global minimum is approximately 0.292579 near
/// (0,plus or minus 1.25313) and coordinate-swapped points.
pub fn schaffer_4(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        0.5 + ((x[0] * x[0] - x[1] * x[1]).abs().sin().cos().powi(2) - 0.5)
            / (1.0 + 0.001 * (x[0] * x[0] + x[1] * x[1])).powi(2)
    })
}

/// Evaluate Bukin N.6's absolute-value ridge for finite real two-coordinate rows.
/// Return 100*sqrt(abs(y-0.01*x^2))+0.01*abs(x+10). Its global minimum is zero at (-10,1).
pub fn bukin_6(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        100.0 * (x[1] - 0.01 * x[0] * x[0]).abs().sqrt() + 0.01 * (x[0] + 10.0).abs()
    })
}

/// Evaluate Eggholder's oscillatory objective for finite real two-coordinate rows.
/// Return one scalar per row. On `[-512,512]^2`, the minimum is approximately -959.640663
/// near (512,404.231805). This bounded-domain reference does not apply outside that box.
pub fn eggholder(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        -(x[1] + 47.0) * (x[1] + 0.5 * x[0] + 47.0).abs().sqrt().sin()
            - x[0] * (x[0] - x[1] - 47.0).abs().sqrt().sin()
    })
}

/// Evaluate Shubert's product of five-term trigonometric sums for finite real two-coordinate rows.
/// Return one scalar per row. On `[-10,10]^2`, there are multiple minima approximately -186.730909.
/// One representative is approximately (-7.083506,4.858057).
pub fn shubert(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        x.iter()
            .map(|x| {
                (1..=5)
                    .map(|i| i as f64 * ((i + 1) as f64 * x + i as f64).cos())
                    .sum::<f64>()
            })
            .product()
    })
}

/// Evaluate Bohachevsky N.1 for finite real two-coordinate rows.
/// Return x^2+2*y^2-0.3*cos(3*pi*x)-0.4*cos(4*pi*y)+0.7. Its global minimum is zero at the origin.
pub fn bohachevsky_1(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        x[0] * x[0] + 2.0 * x[1] * x[1]
            - 0.3 * (3.0 * PI * x[0]).cos()
            - 0.4 * (4.0 * PI * x[1]).cos()
            + 0.7
    })
}

/// Evaluate Bohachevsky N.2 for finite real two-coordinate rows.
/// Return x^2+2*y^2-0.3*cos(3*pi*x)*cos(4*pi*y)+0.3. Its global minimum is zero at the origin.
pub fn bohachevsky_2(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        x[0] * x[0] + 2.0 * x[1] * x[1] - 0.3 * (3.0 * PI * x[0]).cos() * (4.0 * PI * x[1]).cos()
            + 0.3
    })
}

/// Evaluate Bohachevsky N.3 for finite real two-coordinate rows.
/// Return x^2+2*y^2-0.3*cos(3*pi*x+4*pi*y)+0.3. Its global minimum is zero at the origin.
pub fn bohachevsky_3(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        x[0] * x[0] + 2.0 * x[1] * x[1] - 0.3 * (3.0 * PI * x[0] + 4.0 * PI * x[1]).cos() + 0.3
    })
}

/// Evaluate Levy N.13's sine-weighted squared residuals for finite real two-coordinate rows.
/// Return one scalar per row. Its global minimum is zero at (1,1), up to rounding.
pub fn levy_13(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        (3.0 * PI * x[0]).sin().powi(2)
            + (x[0] - 1.0).powi(2) * (1.0 + (3.0 * PI * x[1]).sin().powi(2))
            + (x[1] - 1.0).powi(2) * (1.0 + (TAU * x[1]).sin().powi(2))
    })
}

/// Evaluate Forrester et al. (2008) for finite one-coordinate rows.
/// Return (6*x-2)^2*sin(12*x-4). On `[0,1]`, the minimum is approximately -6.020740
/// near x=0.757249. The unrestricted formula does not have this lower bound.
pub fn forrester_2008(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(1), 1, |x| {
        (6.0 * x[0] - 2.0).powi(2) * (12.0 * x[0] - 4.0).sin()
    })
}

/// Evaluate Gramacy-Lee (2012) for finite one-coordinate rows, including the removable x=0 limit.
/// Return sin(10*pi*x)/(2*x)+(x-1)^4; at zero return 5*pi+1.
/// On `[0.5,2.5]`, the minimum is approximately -0.869011 near x=0.548564.
pub fn gramacy_lee_2012(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(1), 1, |x| {
        if x[0] == 0.0 {
            5.0 * PI + 1.0
        } else {
            (10.0 * PI * x[0]).sin() / (2.0 * x[0]) + (x[0] - 1.0).powi(4)
        }
    })
}

/// Evaluate Colville's coupled four-coordinate polynomial for finite real four-coordinate rows.
/// Return one scalar per row. The global minimum is zero at (1,1,1,1).
/// Its two Rosenbrock-style pairs are coupled through their second coordinates.
pub fn colville(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(4), 4, |x| {
        100.0 * (x[0] * x[0] - x[1]).powi(2)
            + (x[0] - 1.0).powi(2)
            + (x[2] - 1.0).powi(2)
            + 90.0 * (x[2] * x[2] - x[3]).powi(2)
            + 10.1 * ((x[1] - 1.0).powi(2) + (x[3] - 1.0).powi(2))
            + 19.8 * (x[1] - 1.0) * (x[3] - 1.0)
    })
}

/// Evaluate De Jong N.5's reciprocal wells for finite real two-coordinate rows.
/// Return one positive scalar per row. The canonical centers form a 5-by-5 grid from -32 to 32.
/// On `[-65.536,65.536]^2`, the minimum is approximately 0.998004 near (-32,-32).
pub fn dejong5(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    let coordinates = [-32.0, -16.0, 0.0, 16.0, 32.0];
    rows(points, Some(2), 2, |x| {
        1.0 / (0.002
            + (0..25)
                .map(|i| {
                    1.0 / ((i + 1) as f64
                        + (x[0] - coordinates[i % 5]).powi(6)
                        + (x[1] - coordinates[i / 5]).powi(6))
                })
                .sum::<f64>())
    })
}

/// Evaluate the canonical three-dimensional Hartman Gaussian wells for finite three-coordinate rows.
/// Return the negative weighted exponential sum. On `[0,1]^3`, the minimum is approximately -3.86278
/// near (0.114614,0.555649,0.852547). The usual four positive coefficients are retained.
/// The tables are those of Surjanovic and Bingham, Virtual Library of Simulation Experiments
/// (<https://www.sfu.ca/~ssurjano/hart3.html>), with centers to four decimals.
pub fn hartman3(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    let weights = [
        [3.0, 10.0, 30.0],
        [0.1, 10.0, 35.0],
        [3.0, 10.0, 30.0],
        [0.1, 10.0, 35.0],
    ];
    let centers = [
        [0.3689, 0.1170, 0.2673],
        [0.4699, 0.4387, 0.7470],
        [0.1091, 0.8732, 0.5547],
        [0.0381, 0.5743, 0.8828],
    ];
    rows(points, Some(3), 3, |x| {
        -hartman_terms(x, &weights, &centers)
    })
}

const HARTMAN_SIX_WEIGHTS: [[f64; 6]; 4] = [
    [10.0, 3.0, 17.0, 3.5, 1.7, 8.0],
    [0.05, 10.0, 17.0, 0.1, 8.0, 14.0],
    [3.0, 3.5, 1.7, 10.0, 17.0, 8.0],
    [17.0, 8.0, 0.05, 10.0, 0.1, 14.0],
];
const HARTMAN_SIX_CENTERS: [[f64; 6]; 4] = [
    [0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886],
    [0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991],
    [0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650],
    [0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381],
];

/// Evaluate the normalized four-dimensional Hartman function for four-coordinate rows.
/// Return (1.1-exponential_sum)/0.839, using the first four columns of the six-dimensional tables.
/// A numerical reference minimum on `[0,1]^4` is approximately -3.13449414 near
/// (0.187395,0.194152,0.557918,0.264780). This is an attained reference, without a global certificate.
/// The normalization is part of this function's contract, not an objective scaling option.
pub fn hartman4(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(4), 4, |x| {
        (1.1 - hartman_terms(x, &HARTMAN_SIX_WEIGHTS, &HARTMAN_SIX_CENTERS)) / 0.839
    })
}

/// Evaluate canonical six-dimensional Hartman wells for finite six-coordinate rows.
/// Return the negative weighted exponential sum. On `[0,1]^6`, the minimum is approximately -3.32237
/// near (0.20169,0.150011,0.476874,0.275332,0.311652,0.6573).
pub fn hartman6(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(6), 6, |x| {
        -hartman_terms(x, &HARTMAN_SIX_WEIGHTS, &HARTMAN_SIX_CENTERS)
    })
}

/// Sum four coefficient-weighted Gaussian terms using the input coordinate count from fixed tables.
/// Inputs have at most N coordinates; return the nonnegative exponential sum before normalization.
fn hartman_terms<const N: usize>(
    x: ArrayView1<'_, f64>,
    weights: &[[f64; N]; 4],
    centers: &[[f64; N]; 4],
) -> f64 {
    [1.0, 1.2, 3.0, 3.2]
        .iter()
        .enumerate()
        .map(|(i, coefficient)| {
            let distance = x
                .iter()
                .enumerate()
                .map(|(j, x)| weights[i][j] * (x - centers[i][j]).powi(2))
                .sum::<f64>();
            coefficient * (-distance).exp()
        })
        .sum()
}

/// Evaluate the canonical five-term two-coordinate Langermann objective for finite rows.
/// Return a coefficient-weighted sum of damped cosines of squared center distances.
/// A numerical reference minimum on `[0,10]^2` is approximately -4.15580929 near (2.793402,1.597232).
/// This is an attained reference, without a global certificate. The sign is the positive-sum convention.
pub fn langermann(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    let coefficients = Array1::from_vec(vec![1.0, 2.0, 5.0, 2.0, 3.0]);
    let centers = ndarray::array![[3.0, 5.0], [5.0, 2.0], [2.0, 1.0], [1.0, 4.0], [7.0, 9.0]];
    langermann_with_terms(points, coefficients.view(), centers.view())
}

/// Evaluate custom Langermann terms for rows in any positive dimension.
///
/// `coefficients` holds one finite coefficient per center. `centers` has one row per term and one
/// column per design coordinate. Custom terms change the minimum; no minimizer is stated.
///
/// # Errors
///
/// Also returns [`DesignOptError::InvalidInput`] without a term, for a nonfinite coefficient or
/// center, or when the shapes do not match.
pub fn langermann_with_terms(
    points: ArrayView2<'_, f64>,
    coefficients: ArrayView1<'_, f64>,
    centers: ArrayView2<'_, f64>,
) -> Result<Array1<f64>> {
    if coefficients.is_empty()
        || coefficients.len() != centers.nrows()
        || centers.ncols() != points.ncols()
        || coefficients
            .iter()
            .chain(centers.iter())
            .any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "Langermann needs finite aligned coefficients and center rows".into(),
        ));
    }
    rows(points, None, 1, |x| {
        centers
            .rows()
            .into_iter()
            .zip(coefficients)
            .map(|(center, coefficient)| {
                let distance = x
                    .iter()
                    .zip(center)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>();
                if distance.is_infinite() {
                    0.0
                } else {
                    coefficient * (-distance / PI).exp() * (PI * distance).cos()
                }
            })
            .sum()
    })
}

/// Evaluate the peaks surface for finite real two-coordinate rows.
/// Return three polynomial-weighted Gaussian terms:
/// `3(1-x)^2 exp(-x^2-(y+1)^2) - 10(x/5-x^3-y^5) exp(-x^2-y^2) - exp(-(x+1)^2-y^2)/3`.
/// The global minimum is approximately -6.55113 near (0.22828,-1.62553). The usual plotting domain is `[-3,3]^2`.
pub fn peaks(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    rows(points, Some(2), 2, |x| {
        3.0 * (1.0 - x[0]).powi(2) * (-x[0] * x[0] - (x[1] + 1.0).powi(2)).exp()
            - 10.0 * (x[0] / 5.0 - x[0].powi(3) - x[1].powi(5)) * (-x[0] * x[0] - x[1] * x[1]).exp()
            - (-(x[0] + 1.0).powi(2) - x[1] * x[1]).exp() / 3.0
    })
}

/// Evaluate the Perm 0,d,beta coupled power-residual objective for finite real rows and finite beta.
/// Return a nonnegative squared-residual sum. Its global minimum is zero at x_i=1/i, with one-based i.
/// The registry uses beta=10. Degenerate beta choices can create additional zero minimizers.
pub fn perm0db(points: ArrayView2<'_, f64>, beta: f64) -> Result<Array1<f64>> {
    if !beta.is_finite() {
        return Err(DesignOptError::InvalidInput("beta must be finite".into()));
    }
    // The target term (1/j)^k does not depend on the row, so compute it once per call.
    let target_powers = power_table(points, |index, power| (1.0 / index).powf(power));
    rows(points, None, 1, |x| {
        (1..=x.len())
            .map(|power| {
                x.iter()
                    .enumerate()
                    .map(|(j, x)| {
                        let index = (j + 1) as f64;
                        (index + beta) * (x.powf(power as f64) - target_powers[(power - 1, j)])
                    })
                    .sum::<f64>()
                    .powi(2)
            })
            .sum()
    })
}

/// Tabulate a row-independent term t(j, k) of a d-coordinate benchmark for powers k = 1..d.
///
/// Return a d by d table whose entry (k - 1, j - 1) is `term(j, k)` with one-based j and k.
/// The same expression evaluates each entry, so a table entry equals the term in every row.
/// An empty sample matrix returns an empty table, so no work runs before validation needs it.
fn power_table(points: ArrayView2<'_, f64>, term: impl Fn(f64, f64) -> f64) -> Array2<f64> {
    let size = if points.nrows() == 0 {
        0
    } else {
        points.ncols()
    };
    Array2::from_shape_fn((size, size), |(power, j)| {
        term((j + 1) as f64, (power + 1) as f64)
    })
}

/// Evaluate the Perm d,beta coupled scaled-power objective for finite real rows and finite beta.
/// Return a nonnegative squared-residual sum. Its global minimum is zero at x_i=i, with one-based i.
/// The registry uses beta=0.5. Degenerate beta choices can create additional zero minimizers.
pub fn permdb(points: ArrayView2<'_, f64>, beta: f64) -> Result<Array1<f64>> {
    if !beta.is_finite() {
        return Err(DesignOptError::InvalidInput("beta must be finite".into()));
    }
    // The weight term j^k does not depend on the row, so compute it once per call.
    let index_powers = power_table(points, |index, power| index.powf(power));
    rows(points, None, 1, |x| {
        (1..=x.len())
            .map(|power| {
                x.iter()
                    .enumerate()
                    .map(|(j, x)| {
                        let index = (j + 1) as f64;
                        (index_powers[(power - 1, j)] + beta)
                            * ((x / index).powf(power as f64) - 1.0)
                    })
                    .sum::<f64>()
                    .powi(2)
            })
            .sum()
    })
}

/// Evaluate coordinate power-sum residuals for rows of positive dimension d.
///
/// `targets` supplies d finite sums for the powers one through d. `None` uses `[8,18,44,114]`,
/// which needs four coordinates. The result is a nonnegative squared-residual sum. The default
/// targets have the global minimum zero at every permutation of (1,2,2,3). Custom targets need
/// not admit any zero-residual real design.
///
/// # Errors
///
/// Also returns [`DesignOptError::InvalidInput`] for a nonfinite target or a target count other
/// than d.
pub fn power_sum(
    points: ArrayView2<'_, f64>,
    targets: Option<ArrayView1<'_, f64>>,
) -> Result<Array1<f64>> {
    let defaults = ndarray::array![8.0, 18.0, 44.0, 114.0];
    let targets = targets.unwrap_or(defaults.view());
    if targets.len() != points.ncols() || targets.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "power_sum needs one finite target per coordinate; defaults require four coordinates"
                .into(),
        ));
    }
    rows(points, None, 1, |x| {
        targets
            .iter()
            .enumerate()
            .map(|(i, target)| {
                (x.iter().map(|x| x.powf((i + 1) as f64)).sum::<f64>() - target).powi(2)
            })
            .sum()
    })
}

/// Evaluate the five-well four-coordinate Shekel objective for finite real rows.
/// Return a negative sum of reciprocal shifted squared distances. On `[0,10]^4`, the minimum is
/// approximately -10.1532 near (4,4,4,4). Positive offsets keep every denominator nonzero.
pub fn shekel(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    let centers = [
        [4.0, 4.0, 4.0, 4.0],
        [1.0, 1.0, 1.0, 1.0],
        [8.0, 8.0, 8.0, 8.0],
        [6.0, 6.0, 6.0, 6.0],
        [3.0, 7.0, 3.0, 7.0],
    ];
    let offsets = [0.1, 0.2, 0.2, 0.4, 0.4];
    rows(points, Some(4), 4, |x| {
        -(0..5)
            .map(|i| {
                1.0 / (offsets[i]
                    + x.iter()
                        .zip(centers[i])
                        .map(|(x, center)| (x - center).powi(2))
                        .sum::<f64>())
            })
            .sum::<f64>()
    })
}

/// Evaluate the pull-in displacement and voltage of an electrostatic parallel-plate actuator.
///
/// Each row holds three or four strictly positive finite values: the rest gap in micrometers, the
/// area in square micrometers, the stiffness in newtons per meter, and optionally the
/// permittivity in picofarads per meter (default: vacuum permittivity). The two output columns
/// are the displacement in micrometers (one third of the gap) and the voltage in volts. Force
/// equilibrium loses stability at the voltage sqrt(8*k*gap^3/(27*permittivity*area)). The model
/// assumes a linear spring, parallel plates, constant permittivity, and a uniform electric field.
/// Without bounds, the infimum of both outputs is zero and is not attained.
///
/// # Errors
///
/// Also returns [`DesignOptError::InvalidInput`] for a nonpositive value. An output that
/// underflows or overflows returns [`DesignOptError::Numerical`], not a false zero or infinity.
pub fn electrostatic_parallel_plate_micro_actuator_model(
    points: ArrayView2<'_, f64>,
) -> Result<Array2<f64>> {
    if ![3, 4].contains(&points.ncols()) || points.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err(DesignOptError::InvalidInput(
            "micro-actuator requires three or four strictly positive finite physical inputs".into(),
        ));
    }
    let mut output = Array2::zeros((points.nrows(), 2));
    for (i, x) in points.rows().into_iter().enumerate() {
        let permittivity_log = if x.len() == 4 {
            x[3].ln() + 1e-12f64.ln()
        } else {
            8.8541878128e-12f64.ln()
        };
        let voltage_log = 0.5
            * ((8.0f64 / 27.0).ln() + x[2].ln() + 3.0 * (x[0].ln() + 1e-6f64.ln())
                - permittivity_log
                - x[1].ln()
                - 1e-12f64.ln());
        output[(i, 0)] = x[0] / 3.0;
        output[(i, 1)] = voltage_log.exp();
    }
    if output.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err(DesignOptError::Numerical(
            "positive micro-actuator output is not representable".into(),
        ));
    }
    Ok(output)
}

/// Evaluate pull-in displacement and the base-10 logarithm of the pull-in voltage.
///
/// The inputs and the errors are those of
/// [`electrostatic_parallel_plate_micro_actuator_model`]. Column one is the pull-in displacement
/// in micrometers, unchanged. Column two is `log10(v)`, where `v` is the pull-in voltage in volts
/// of the same row.
///
/// Over the micro-actuator study domain, the voltage spans several orders of magnitude. A
/// regression surrogate that fits such an output directly is dominated by the largest values, and
/// each refit of its hyperparameters can change the fit near the requirement limit a lot. The
/// logarithm gives a well-scaled output. It is strictly increasing, so `v <= 100` holds exactly
/// when `log10(v) <= 2` in exact arithmetic: both outputs have the same good designs and the same
/// classification boundary. Limit: the floating-point logarithm rounds, so a voltage within a few
/// units in the last place of the limit can get the other label.
pub fn electrostatic_parallel_plate_micro_actuator_log10_voltage_model(
    points: ArrayView2<'_, f64>,
) -> Result<Array2<f64>> {
    let mut output = electrostatic_parallel_plate_micro_actuator_model(points)?;
    output.column_mut(1).mapv_inplace(f64::log10);
    Ok(output)
}

/// Evaluate Trid and Zakharov together for finite two-coordinate rows.
/// Return two minimization columns, in that order. Individual minima are -2 at (2,2) and zero at (0,0).
/// These different minimizers create competing objectives; no single joint minimum is asserted.
pub fn trid_zakharov(points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    composite(points, 2, trid, zakharov)
}

/// Evaluate Goldstein-Price and three-hump camel together for finite two-coordinate rows.
/// Return two minimization columns. Individual minima are three at (0,-1) and zero at (0,0).
/// Different minimizers create a tradeoff; no unique Pareto front formula is asserted.
pub fn goldstein_price_three_hump_camel(points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    composite(points, 2, goldstein_price, three_hump_camel)
}

/// Evaluate Colville and Dixon-Price together for finite four-coordinate rows.
/// Return two minimization columns. Each individual objective has minimum zero at its own minimizer.
/// Colville uses all ones; Dixon-Price uses its documented positive root sequence.
pub fn colville_dixon_price(points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    composite(points, 4, colville, dixon_price)
}

/// Built-in scalar or vector benchmark function. It does not clip designs to a box.
#[derive(Clone, Copy, Debug)]
pub enum BenchmarkFunction {
    /// One finite output per input design row.
    Scalar(fn(ArrayView2<'_, f64>) -> Result<Array1<f64>>),
    /// Several finite response columns per input design row.
    Vector(fn(ArrayView2<'_, f64>) -> Result<Array2<f64>>),
}

impl BenchmarkFunction {
    /// Evaluate design rows and return a matrix with one response per column.
    ///
    /// A scalar function gives a one-column matrix.
    ///
    /// # Errors
    ///
    /// The errors of the wrapped function (see the [module docs](self#errors)).
    pub fn evaluate(self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        match self {
            Self::Scalar(function) => Ok(function(points)?.insert_axis(Axis(1))),
            Self::Vector(function) => function(points),
        }
    }
}

/// Whether a benchmark study classifies designs by requirements or explores the response shape.
///
/// In an all-good study, every design in the stated domain is good, so no requirement boundary
/// separates good and bad designs. The regime describes the study only. It does not change the
/// formula or clip designs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BenchmarkRegime {
    /// The study compares responses with its configured requirements.
    RequirementClassification,
    /// Every design in the stated domain is good; the study explores the response shape only.
    AllGoodShapeOnly,
}

impl BenchmarkRegime {
    /// Return the stable name: `requirement-classification` or `all-good-shape-only`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RequirementClassification => "requirement-classification",
            Self::AllGoodShapeOnly => "all-good-shape-only",
        }
    }
}

/// Named benchmark study: a function, its search bounds, desired response limits, and coordinate
/// roles.
///
/// The desired limits describe a design task, not a known function minimum. The metadata does not
/// clip inputs. The registry records are immutable; clone a record to change a local copy, then
/// call [`BenchmarkDefinition::validate`].
#[derive(Clone, Debug)]
pub struct BenchmarkDefinition {
    /// Exact case-sensitive registry key.
    pub key: String,
    /// Human-readable display label.
    pub display_name: String,
    /// Benchmark function of the study.
    pub function: BenchmarkFunction,
    /// Finite ordered lower search bounds, with one coordinate per entry.
    pub design_space_lower_bound: Array1<f64>,
    /// Finite ordered upper search bounds, one per coordinate.
    pub design_space_upper_bound: Array1<f64>,
    /// Desired lower response limits. Negative infinity marks no lower requirement.
    pub desired_output_lower_limit: Array1<f64>,
    /// Desired upper response limits. Positive infinity marks no upper requirement.
    pub desired_output_upper_limit: Array1<f64>,
    /// One flag per design coordinate. True marks an early-decision coordinate in the A-space;
    /// false marks a late-decision (compensation) coordinate in the B-space.
    pub compensation_is_a_space: Vec<bool>,
    /// Whether the stated task classifies requirements or explores an all-good response shape.
    pub regime: BenchmarkRegime,
    /// One human-readable name per response column, in the callback's output order.
    pub output_names: Vec<String>,
    /// One unit label per response column. A response without physical units is dimensionless.
    pub output_units: Vec<String>,
}

impl BenchmarkDefinition {
    /// Check the metadata: names, design bounds, response limits, coordinate roles, and output
    /// names and units.
    ///
    /// The function checks its own evaluation inputs.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for an empty key or display name, empty or
    /// nonfinite or unordered design bounds, response limits that are empty, NaN, or unordered,
    /// or any length mismatch between the bounds, the roles, the limits, and the output names and
    /// units.
    pub fn validate(&self) -> Result<()> {
        let lower = &self.design_space_lower_bound;
        let upper = &self.design_space_upper_bound;
        let out_lower = &self.desired_output_lower_limit;
        let out_upper = &self.desired_output_upper_limit;
        if self.key.is_empty()
            || self.display_name.is_empty()
            || lower.is_empty()
            || lower.len() != upper.len()
            || lower.len() != self.compensation_is_a_space.len()
            || lower
                .iter()
                .zip(upper)
                .any(|(a, b)| !a.is_finite() || !b.is_finite() || a > b)
            || out_lower.is_empty()
            || out_lower.len() != out_upper.len()
            || self.output_names.len() != out_lower.len()
            || self.output_units.len() != out_lower.len()
            || out_lower
                .iter()
                .zip(out_upper)
                .any(|(a, b)| a.is_nan() || b.is_nan() || a > b)
        {
            return Err(DesignOptError::InvalidInput("benchmark metadata requires named, aligned, ordered bounds, response limits, coordinate roles, and output metadata".into()));
        }
        Ok(())
    }
}

/// Return the registry study with the exact case-sensitive key `name`.
///
/// # Errors
///
/// Returns [`DesignOptError::InvalidInput`] for an unknown key.
pub fn get_benchmark(name: &str) -> Result<&'static BenchmarkDefinition> {
    BENCHMARK_REGISTRY
        .iter()
        .find(|entry| entry.key == name)
        .ok_or_else(|| {
            DesignOptError::InvalidInput(format!("unknown benchmark registry key: {name}"))
        })
}

/// Evaluate registry-default Michalewicz responses with steepness ten for finite real design rows.
fn registry_michalewicz(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    michalewicz(points, 10)
}

/// Evaluate registry-default Perm 0,d,beta responses with beta ten for finite real design rows.
fn registry_perm0db(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    perm0db(points, 10.0)
}

/// Evaluate registry-default Perm d,beta responses with beta one-half for finite real design rows.
fn registry_permdb(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    permdb(points, 0.5)
}

/// Evaluate registry-default four-coordinate power sums with the standard finite target vector.
fn registry_power_sum(points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    power_sum(points, None)
}

/// Immutable registry of the named benchmark studies, built once on first use.
pub static BENCHMARK_REGISTRY: LazyLock<Vec<BenchmarkDefinition>> = LazyLock::new(|| {
    vec![
        BenchmarkDefinition {
            key: "Ackley-2".into(),
            display_name: "Ackley (2D)".into(),
            function: BenchmarkFunction::Scalar(ackley),
            design_space_lower_bound: Array1::from_vec(vec![-5.0, -5.0]),
            design_space_upper_bound: Array1::from_vec(vec![5.0, 5.0]),
            desired_output_lower_limit: Array1::from_vec(vec![3.0]),
            desired_output_upper_limit: Array1::from_vec(vec![6.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Ackley-10-RegularLimits".into(),
            display_name: "Ackley (10D)".into(),
            function: BenchmarkFunction::Scalar(ackley),
            design_space_lower_bound: Array1::from_vec(vec![
                -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0,
            ]),
            design_space_upper_bound: Array1::from_vec(vec![
                5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0,
            ]),
            desired_output_lower_limit: Array1::from_vec(vec![4.0]),
            desired_output_upper_limit: Array1::from_vec(vec![8.0]),
            compensation_is_a_space: vec![
                true, true, true, true, true, false, false, false, false, false,
            ],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Ackley-10-WavyLimits".into(),
            display_name: "Ackley (10D)".into(),
            function: BenchmarkFunction::Scalar(ackley),
            design_space_lower_bound: Array1::from_vec(vec![
                -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0,
            ]),
            design_space_upper_bound: Array1::from_vec(vec![
                5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0,
            ]),
            desired_output_lower_limit: Array1::from_vec(vec![8.0]),
            desired_output_upper_limit: Array1::from_vec(vec![11.0]),
            compensation_is_a_space: vec![
                true, true, true, true, true, false, false, false, false, false,
            ],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Beale".into(),
            display_name: "Beale (2D)".into(),
            function: BenchmarkFunction::Scalar(beale),
            design_space_lower_bound: Array1::from_vec(vec![-4.5, -4.5]),
            design_space_upper_bound: Array1::from_vec(vec![4.5, 4.5]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![20.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Bohachevsky1".into(),
            display_name: "Bohachevsky1 (2D)".into(),
            function: BenchmarkFunction::Scalar(bohachevsky_1),
            design_space_lower_bound: Array1::from_vec(vec![-100.0, -100.0]),
            design_space_upper_bound: Array1::from_vec(vec![100.0, 100.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![500.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Bohachevsky2".into(),
            display_name: "Bohachevsky2 (2D)".into(),
            function: BenchmarkFunction::Scalar(bohachevsky_2),
            design_space_lower_bound: Array1::from_vec(vec![-100.0, -100.0]),
            design_space_upper_bound: Array1::from_vec(vec![100.0, 100.0]),
            desired_output_lower_limit: Array1::from_vec(vec![1000.0]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Bohachevsky3".into(),
            display_name: "Bohachevsky3 (2D)".into(),
            function: BenchmarkFunction::Scalar(bohachevsky_3),
            design_space_lower_bound: Array1::from_vec(vec![-100.0, -100.0]),
            design_space_upper_bound: Array1::from_vec(vec![100.0, 100.0]),
            desired_output_lower_limit: Array1::from_vec(vec![500.0]),
            desired_output_upper_limit: Array1::from_vec(vec![1000.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Booth".into(),
            display_name: "Booth (2D)".into(),
            function: BenchmarkFunction::Scalar(booth),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![100.0]),
            compensation_is_a_space: vec![false, true],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Branin".into(),
            display_name: "Branin (2D)".into(),
            function: BenchmarkFunction::Scalar(branin),
            design_space_lower_bound: Array1::from_vec(vec![-5.0, 0.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 15.0]),
            desired_output_lower_limit: Array1::from_vec(vec![10.0]),
            desired_output_upper_limit: Array1::from_vec(vec![20.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Bukin6".into(),
            display_name: "Bukin Function N. 6 (2D)".into(),
            function: BenchmarkFunction::Scalar(bukin_6),
            design_space_lower_bound: Array1::from_vec(vec![-15.0, -3.0]),
            design_space_upper_bound: Array1::from_vec(vec![-5.0, 3.0]),
            desired_output_lower_limit: Array1::from_vec(vec![10.0]),
            desired_output_upper_limit: Array1::from_vec(vec![40.0]),
            compensation_is_a_space: vec![false, true],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Colville".into(),
            display_name: "Colville (4D)".into(),
            function: BenchmarkFunction::Scalar(colville),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0, -10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0, 10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![100000.0]),
            desired_output_upper_limit: Array1::from_vec(vec![200000.0]),
            compensation_is_a_space: vec![true, false, true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "CrossInTray".into(),
            display_name: "Cross-in-Tray (2D)".into(),
            function: BenchmarkFunction::Scalar(cross_in_tray),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![-1.6]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Dejong5".into(),
            display_name: "Dejong Function N. 5 (2D)".into(),
            function: BenchmarkFunction::Scalar(dejong5),
            design_space_lower_bound: Array1::from_vec(vec![-65.536, -65.536]),
            design_space_upper_bound: Array1::from_vec(vec![65.536, 65.536]),
            desired_output_lower_limit: Array1::from_vec(vec![100.0]),
            desired_output_upper_limit: Array1::from_vec(vec![400.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "DixonPrice-2".into(),
            display_name: "Dixon-Price (2D)".into(),
            function: BenchmarkFunction::Scalar(dixon_price),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![20.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "DixonPrice-10".into(),
            display_name: "Dixon-Price (10D)".into(),
            function: BenchmarkFunction::Scalar(dixon_price),
            design_space_lower_bound: Array1::from_vec(vec![
                -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0,
            ]),
            design_space_upper_bound: Array1::from_vec(vec![
                10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0,
            ]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![2000.0]),
            compensation_is_a_space: vec![
                true, true, true, true, true, false, false, false, false, false,
            ],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "DropWave".into(),
            display_name: "Drop-Wave (2D)".into(),
            function: BenchmarkFunction::Scalar(drop_wave),
            design_space_lower_bound: Array1::from_vec(vec![-5.12, -5.12]),
            design_space_upper_bound: Array1::from_vec(vec![5.12, 5.12]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![-0.5]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Easom".into(),
            display_name: "Easom (2D)".into(),
            function: BenchmarkFunction::Scalar(easom),
            design_space_lower_bound: Array1::from_vec(vec![0.0, 0.0]),
            design_space_upper_bound: Array1::from_vec(vec![7.0, 7.0]),
            desired_output_lower_limit: Array1::from_vec(vec![-0.6]),
            desired_output_upper_limit: Array1::from_vec(vec![-0.4]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Eggholder".into(),
            display_name: "Eggholder (2D)".into(),
            function: BenchmarkFunction::Scalar(eggholder),
            design_space_lower_bound: Array1::from_vec(vec![-512.0, -512.0]),
            design_space_upper_bound: Array1::from_vec(vec![512.0, 512.0]),
            desired_output_lower_limit: Array1::from_vec(vec![0.0]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "ForresterEtAl2008".into(),
            display_name: "Forrester et al. (2008) (1D)".into(),
            function: BenchmarkFunction::Scalar(forrester_2008),
            design_space_lower_bound: Array1::from_vec(vec![0.0]),
            design_space_upper_bound: Array1::from_vec(vec![1.0]),
            desired_output_lower_limit: Array1::from_vec(vec![0.0]),
            desired_output_upper_limit: Array1::from_vec(vec![5.0]),
            compensation_is_a_space: vec![true],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "GoldsteinPrice".into(),
            display_name: "Goldstein-Price (2D)".into(),
            function: BenchmarkFunction::Scalar(goldstein_price),
            design_space_lower_bound: Array1::from_vec(vec![-2.0, -2.0]),
            design_space_upper_bound: Array1::from_vec(vec![2.0, 2.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![500.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "GramacyLee2012".into(),
            display_name: "Gramacy and Lee (2012) (1D)".into(),
            function: BenchmarkFunction::Scalar(gramacy_lee_2012),
            design_space_lower_bound: Array1::from_vec(vec![0.0]),
            design_space_upper_bound: Array1::from_vec(vec![1.0]),
            desired_output_lower_limit: Array1::from_vec(vec![-2.0]),
            desired_output_upper_limit: Array1::from_vec(vec![2.0]),
            compensation_is_a_space: vec![true],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Griewank-2".into(),
            display_name: "Griewank (2D)".into(),
            function: BenchmarkFunction::Scalar(griewank),
            design_space_lower_bound: Array1::from_vec(vec![-5.0, -5.0]),
            design_space_upper_bound: Array1::from_vec(vec![5.0, 5.0]),
            desired_output_lower_limit: Array1::from_vec(vec![1.5]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Hartman3".into(),
            display_name: "Hartman (3D)".into(),
            function: BenchmarkFunction::Scalar(hartman3),
            design_space_lower_bound: Array1::from_vec(vec![0.0, 0.0, 0.0]),
            design_space_upper_bound: Array1::from_vec(vec![1.0, 1.0, 1.0]),
            desired_output_lower_limit: Array1::from_vec(vec![-0.7]),
            desired_output_upper_limit: Array1::from_vec(vec![-0.3]),
            compensation_is_a_space: vec![true, true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Hartman4".into(),
            display_name: "Hartman (4D)".into(),
            function: BenchmarkFunction::Scalar(hartman4),
            design_space_lower_bound: Array1::from_vec(vec![0.0, 0.0, 0.0, 0.0]),
            design_space_upper_bound: Array1::from_vec(vec![1.0, 1.0, 1.0, 1.0]),
            desired_output_lower_limit: Array1::from_vec(vec![-0.7]),
            desired_output_upper_limit: Array1::from_vec(vec![-0.3]),
            compensation_is_a_space: vec![true, true, false, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Hartman6".into(),
            display_name: "Hartman (6D)".into(),
            function: BenchmarkFunction::Scalar(hartman6),
            design_space_lower_bound: Array1::from_vec(vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            design_space_upper_bound: Array1::from_vec(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            desired_output_lower_limit: Array1::from_vec(vec![-0.3]),
            desired_output_upper_limit: Array1::from_vec(vec![-0.1]),
            compensation_is_a_space: vec![true, true, true, false, false, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "HolderTable".into(),
            display_name: "Holder Table (2D)".into(),
            function: BenchmarkFunction::Scalar(holder_table),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![-10.0]),
            desired_output_upper_limit: Array1::from_vec(vec![-5.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Langermann-2".into(),
            display_name: "Langermann (2D)".into(),
            function: BenchmarkFunction::Scalar(langermann),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![-1.0]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Levy-2".into(),
            display_name: "Levy (2D)".into(),
            function: BenchmarkFunction::Scalar(levy),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![134822.0]),
            compensation_is_a_space: vec![false, true],
            regime: BenchmarkRegime::AllGoodShapeOnly,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Levy13".into(),
            display_name: "Levy13 (2D)".into(),
            function: BenchmarkFunction::Scalar(levy_13),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![50.0]),
            desired_output_upper_limit: Array1::from_vec(vec![110.0]),
            compensation_is_a_space: vec![false, true],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Matyas".into(),
            display_name: "Matyas (2D)".into(),
            function: BenchmarkFunction::Scalar(matyas),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![5.0]),
            desired_output_upper_limit: Array1::from_vec(vec![10.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "McCormick".into(),
            display_name: "McCormick (2D)".into(),
            function: BenchmarkFunction::Scalar(mccormick),
            design_space_lower_bound: Array1::from_vec(vec![-1.5, -3.0]),
            design_space_upper_bound: Array1::from_vec(vec![4.0, 4.0]),
            desired_output_lower_limit: Array1::from_vec(vec![3.0]),
            desired_output_upper_limit: Array1::from_vec(vec![10.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Michalewicz-2".into(),
            display_name: "Michalewicz (2D)".into(),
            function: BenchmarkFunction::Scalar(registry_michalewicz),
            design_space_lower_bound: Array1::from_vec(vec![0.0, 0.0]),
            design_space_upper_bound: Array1::from_vec(vec![PI, PI]),
            desired_output_lower_limit: Array1::from_vec(vec![-0.6]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Peaks".into(),
            display_name: "Peaks (2D)".into(),
            function: BenchmarkFunction::Scalar(peaks),
            design_space_lower_bound: Array1::from_vec(vec![-5.0, -5.0]),
            design_space_upper_bound: Array1::from_vec(vec![5.0, 5.0]),
            desired_output_lower_limit: Array1::from_vec(vec![-2.0]),
            desired_output_upper_limit: Array1::from_vec(vec![2.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Perm0DB-2".into(),
            display_name: "Perm Function 0, d, Beta (2D)".into(),
            function: BenchmarkFunction::Scalar(registry_perm0db),
            design_space_lower_bound: Array1::from_vec(vec![-2.0, -2.0]),
            design_space_upper_bound: Array1::from_vec(vec![2.0, 2.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![500.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "PermDB-2".into(),
            display_name: "Perm Function d, Beta (2D)".into(),
            function: BenchmarkFunction::Scalar(registry_permdb),
            design_space_lower_bound: Array1::from_vec(vec![-2.0, -2.0]),
            design_space_upper_bound: Array1::from_vec(vec![2.0, 2.0]),
            desired_output_lower_limit: Array1::from_vec(vec![40.0]),
            desired_output_upper_limit: Array1::from_vec(vec![60.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Powell-4".into(),
            display_name: "Powell (4D)".into(),
            function: BenchmarkFunction::Scalar(powell),
            design_space_lower_bound: Array1::from_vec(vec![-4.0, -4.0, -4.0, -4.0]),
            design_space_upper_bound: Array1::from_vec(vec![5.0, 5.0, 5.0, 5.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY]),
            compensation_is_a_space: vec![true, true, false, false],
            regime: BenchmarkRegime::AllGoodShapeOnly,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "PowerSum-4".into(),
            display_name: "Power Sum (4D)".into(),
            function: BenchmarkFunction::Scalar(registry_power_sum),
            design_space_lower_bound: Array1::from_vec(vec![0.0, 0.0, 0.0, 0.0]),
            design_space_upper_bound: Array1::from_vec(vec![4.0, 4.0, 4.0, 4.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY]),
            compensation_is_a_space: vec![true, false, true, false],
            regime: BenchmarkRegime::AllGoodShapeOnly,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Rastrigin-2".into(),
            display_name: "Rastrigin (2D)".into(),
            function: BenchmarkFunction::Scalar(rastrigin),
            design_space_lower_bound: Array1::from_vec(vec![-5.0, -5.0]),
            design_space_upper_bound: Array1::from_vec(vec![5.0, 5.0]),
            desired_output_lower_limit: Array1::from_vec(vec![40.0]),
            desired_output_upper_limit: Array1::from_vec(vec![50.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Rosenbrock-2".into(),
            display_name: "Rosenbrock (2D)".into(),
            function: BenchmarkFunction::Scalar(rosenbrock),
            design_space_lower_bound: Array1::from_vec(vec![-5.0, -5.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![1000.0]),
            desired_output_upper_limit: Array1::from_vec(vec![20000.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "RotatedHyperEllipsoid-2".into(),
            display_name: "Rotated Hyper-Ellipsoid (2D)".into(),
            function: BenchmarkFunction::Scalar(rotated_hyper_ellipsoid),
            design_space_lower_bound: Array1::from_vec(vec![-65.536, -65.536]),
            design_space_upper_bound: Array1::from_vec(vec![65.536, 65.536]),
            desired_output_lower_limit: Array1::from_vec(vec![2000.0]),
            desired_output_upper_limit: Array1::from_vec(vec![4000.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Schaffer2".into(),
            display_name: "Schaffer2 (2D)".into(),
            function: BenchmarkFunction::Scalar(schaffer_2),
            design_space_lower_bound: Array1::from_vec(vec![-100.0, -100.0]),
            design_space_upper_bound: Array1::from_vec(vec![100.0, 100.0]),
            desired_output_lower_limit: Array1::from_vec(vec![0.3]),
            desired_output_upper_limit: Array1::from_vec(vec![0.6]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Schaffer4".into(),
            display_name: "Schaffer4 (2D)".into(),
            function: BenchmarkFunction::Scalar(schaffer_4),
            design_space_lower_bound: Array1::from_vec(vec![-100.0, -100.0]),
            design_space_upper_bound: Array1::from_vec(vec![100.0, 100.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::AllGoodShapeOnly,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Schwefel-2".into(),
            display_name: "Schwefel (2D)".into(),
            function: BenchmarkFunction::Scalar(schwefel),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![836.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Shekel".into(),
            display_name: "Shekel (4D)".into(),
            function: BenchmarkFunction::Scalar(shekel),
            design_space_lower_bound: Array1::from_vec(vec![0.0, 0.0, 0.0, 0.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0, 10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![-8.0]),
            desired_output_upper_limit: Array1::from_vec(vec![-5.0]),
            compensation_is_a_space: vec![true, true, false, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Shubert".into(),
            display_name: "Shubert (2D)".into(),
            function: BenchmarkFunction::Scalar(shubert),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![-6.0]),
            desired_output_upper_limit: Array1::from_vec(vec![-2.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "SixHumpCamel".into(),
            display_name: "Six-Hump Camel (2D)".into(),
            function: BenchmarkFunction::Scalar(six_hump_camel),
            design_space_lower_bound: Array1::from_vec(vec![-3.0, -2.0]),
            design_space_upper_bound: Array1::from_vec(vec![3.0, 2.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![5.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Sphere-2".into(),
            display_name: "Sphere (2D)".into(),
            function: BenchmarkFunction::Scalar(sphere),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![50.0]),
            desired_output_upper_limit: Array1::from_vec(vec![100.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "StyblinskiTang-2".into(),
            display_name: "Styblinski-Tang (2D)".into(),
            function: BenchmarkFunction::Scalar(styblinski_tang),
            design_space_lower_bound: Array1::from_vec(vec![-5.0, -5.0]),
            design_space_upper_bound: Array1::from_vec(vec![5.0, 5.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![-50.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "SumOfDifferentPowers-2".into(),
            display_name: "Sum of Different Powers (2D)".into(),
            function: BenchmarkFunction::Scalar(sum_of_different_powers),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![200.0]),
            desired_output_upper_limit: Array1::from_vec(vec![400.0]),
            compensation_is_a_space: vec![false, true],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "SumSquares-2".into(),
            display_name: "Sum Squares (2D)".into(),
            function: BenchmarkFunction::Scalar(sum_squares),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![150.0]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY]),
            compensation_is_a_space: vec![false, true],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "ThreeHumpCamel".into(),
            display_name: "Three-Hump Camel (2D)".into(),
            function: BenchmarkFunction::Scalar(three_hump_camel),
            design_space_lower_bound: Array1::from_vec(vec![-2.0, -2.0]),
            design_space_upper_bound: Array1::from_vec(vec![2.0, 2.0]),
            desired_output_lower_limit: Array1::from_vec(vec![0.5]),
            desired_output_upper_limit: Array1::from_vec(vec![1.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Trid-2".into(),
            display_name: "Trid (2D)".into(),
            function: BenchmarkFunction::Scalar(trid),
            design_space_lower_bound: Array1::from_vec(vec![-4.0, -4.0]),
            design_space_upper_bound: Array1::from_vec(vec![4.0, 4.0]),
            desired_output_lower_limit: Array1::from_vec(vec![10.0]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "Zakharov-2".into(),
            display_name: "Zakharov (2D)".into(),
            function: BenchmarkFunction::Scalar(zakharov),
            design_space_lower_bound: Array1::from_vec(vec![-5.0, -5.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![100.0]),
            compensation_is_a_space: vec![false, true],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into()],
            output_units: vec!["dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "TridZakharov".into(),
            display_name: "Trid + Zakharov (2D)".into(),
            function: BenchmarkFunction::Vector(trid_zakharov),
            design_space_lower_bound: Array1::from_vec(vec![-4.0, -4.0]),
            design_space_upper_bound: Array1::from_vec(vec![4.0, 4.0]),
            desired_output_lower_limit: Array1::from_vec(vec![10.0, f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY, 100.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into(), "Output 2".into()],
            output_units: vec!["dimensionless".into(), "dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "GoldsteinPriceThreeHumpCamel".into(),
            display_name: "Goldstein-Price + Three-Hump Camel (2D)".into(),
            function: BenchmarkFunction::Vector(goldstein_price_three_hump_camel),
            design_space_lower_bound: Array1::from_vec(vec![-2.0, -2.0]),
            design_space_upper_bound: Array1::from_vec(vec![2.0, 2.0]),
            desired_output_lower_limit: Array1::from_vec(vec![f64::NEG_INFINITY, 0.5]),
            desired_output_upper_limit: Array1::from_vec(vec![500.0, 1.0]),
            compensation_is_a_space: vec![true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into(), "Output 2".into()],
            output_units: vec!["dimensionless".into(), "dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "ColvilleDixonPrice".into(),
            display_name: "Colville + Dixon-Price (4D)".into(),
            function: BenchmarkFunction::Vector(colville_dixon_price),
            design_space_lower_bound: Array1::from_vec(vec![-10.0, -10.0, -10.0, -10.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 10.0, 10.0, 10.0]),
            desired_output_lower_limit: Array1::from_vec(vec![100000.0, f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![200000.0, 2000.0]),
            compensation_is_a_space: vec![true, true, false, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Output 1".into(), "Output 2".into()],
            output_units: vec!["dimensionless".into(), "dimensionless".into()],
        },
        BenchmarkDefinition {
            key: "MicroActuator3D".into(),
            display_name: "Electrostatic Parallel-Plate Micro Actuator (3D)".into(),
            function: BenchmarkFunction::Vector(electrostatic_parallel_plate_micro_actuator_model),
            design_space_lower_bound: Array1::from_vec(vec![0.5, 400.0, 0.1]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 250000.0, 100.0]),
            desired_output_lower_limit: Array1::from_vec(vec![1.0, f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY, 100.0]),
            compensation_is_a_space: vec![true, true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Pull-in displacement".into(), "Pull-in voltage".into()],
            output_units: vec!["micrometer".into(), "V".into()],
        },
        BenchmarkDefinition {
            key: "MicroActuator3D-Log10Voltage".into(),
            display_name: "Electrostatic Parallel-Plate Micro Actuator, log10 voltage (3D)".into(),
            function: BenchmarkFunction::Vector(
                electrostatic_parallel_plate_micro_actuator_log10_voltage_model,
            ),
            design_space_lower_bound: Array1::from_vec(vec![0.5, 400.0, 0.1]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 250000.0, 100.0]),
            desired_output_lower_limit: Array1::from_vec(vec![1.0, f64::NEG_INFINITY]),
            // log10(100 V) = 2, so the limit keeps the good designs of the volt entry.
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY, 2.0]),
            compensation_is_a_space: vec![true, true, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec![
                "Pull-in displacement".into(),
                "Log10 of pull-in voltage".into(),
            ],
            output_units: vec!["micrometer".into(), "log10(V)".into()],
        },
        BenchmarkDefinition {
            key: "MicroActuator4D".into(),
            display_name: "Electrostatic Parallel-Plate Micro Actuator (4D)".into(),
            function: BenchmarkFunction::Vector(electrostatic_parallel_plate_micro_actuator_model),
            design_space_lower_bound: Array1::from_vec(vec![0.5, 400.0, 0.1, 9.0]),
            design_space_upper_bound: Array1::from_vec(vec![10.0, 250000.0, 100.0, 38.0]),
            desired_output_lower_limit: Array1::from_vec(vec![1.0, f64::NEG_INFINITY]),
            desired_output_upper_limit: Array1::from_vec(vec![f64::INFINITY, 100.0]),
            compensation_is_a_space: vec![true, true, false, false],
            regime: BenchmarkRegime::RequirementClassification,
            output_names: vec!["Pull-in displacement".into(), "Pull-in voltage".into()],
            output_units: vec!["micrometer".into(), "V".into()],
        },
    ]
});

/// Validate finite row inputs, evaluate the supplied scalar formula, and reject nonfinite outputs.
fn rows(
    points: ArrayView2<'_, f64>,
    exact: Option<usize>,
    minimum: usize,
    formula: impl Fn(ArrayView1<'_, f64>) -> f64,
) -> Result<Array1<f64>> {
    if points.ncols() < minimum
        || exact.is_some_and(|n| n != points.ncols())
        || points.iter().any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(format!(
            "benchmark requires finite rows with {} coordinates",
            exact.map_or_else(|| format!("at least {minimum}"), |n| n.to_string())
        )));
    }
    let values = Array1::from_iter(points.rows().into_iter().map(formula));
    if values.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::Numerical(
            "benchmark output is not representable as a finite f64".into(),
        ));
    }
    Ok(values)
}

/// Evaluate two scalar row functions and return their aligned columns after exact dimension validation.
fn composite(
    points: ArrayView2<'_, f64>,
    dimension: usize,
    first: fn(ArrayView2<'_, f64>) -> Result<Array1<f64>>,
    second: fn(ArrayView2<'_, f64>) -> Result<Array1<f64>>,
) -> Result<Array2<f64>> {
    if points.ncols() != dimension {
        return Err(DesignOptError::InvalidInput(format!(
            "composite benchmark requires {dimension} coordinates"
        )));
    }
    let a = first(points)?;
    let b = second(points)?;
    Ok(Array2::from_shape_fn((points.nrows(), 2), |(i, j)| {
        if j == 0 { a[i] } else { b[i] }
    }))
}
