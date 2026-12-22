//! Fixed-size residual problems for least-squares, equation and scalar solvers.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::TAU;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, array};

use super::ReferenceMinimum;
use crate::least_squares::Residual;

/// One Moré-Garbow-Hillstrom residual problem, usable directly as a [`Residual`].
///
/// A square residual with zero reference cost gives a system of equations.
/// A nonzero minimum describes a fit, even when the residual is square.
#[derive(Clone, Debug)]
pub struct ResidualBenchmark {
    /// Name from the collection.
    pub name: &'static str,
    /// Published starting point.
    pub initial_design: Array1<f64>,
    number: usize,
}

impl ResidualBenchmark {
    /// Evaluate the residual at one finite design of the starting width.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid rows and `Numerical` for singular or overflowing formulas.
    pub fn residual(&self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        if point.len() != CASES[self.number - 1].1.len() || !point.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::InvalidInput(format!(
                "{} needs a finite design of the starting width",
                self.name
            )));
        }
        let values = residuals(self.number, point);
        if values.iter().any(|v| !v.is_finite()) {
            return Err(DesignOptError::Numerical(format!(
                "{} residual is undefined or out of range",
                self.name
            )));
        }
        Ok(values)
    }

    /// Return half the squared residual norm at one design.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::residual`] errors and returns `Numerical` on overflow.
    pub fn objective(&self, point: ArrayView1<'_, f64>) -> Result<f64> {
        let r = self.residual(point)?;
        let value = 0.5 * r.dot(&r);
        if !value.is_finite() {
            return Err(DesignOptError::Numerical(
                "least-squares cost is out of range".into(),
            ));
        }
        Ok(value)
    }
}

impl Residual for ResidualBenchmark {
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        self.residual(point)
    }
}

/// Return problem `number` from Moré, Garbow and Hillstrom (1981), at a fixed size.
///
/// Each start, residual and target sum of squares follows the corresponding number
/// in [section 3](https://doi.org/10.1145/355934.355936). The cost is half the
/// published sum of squares. Compare nonzero fit costs to relative tolerance 1e-5
/// because the published values are rounded. Some solution coordinates are numerical.
///
/// # Errors
///
/// Returns `InvalidInput` unless `number` is in 1 to 35.
///
/// # Examples
///
/// ```
/// use designopt_point::benchmarks::more_garbow_hillstrom;
/// use designopt_point::least_squares::{gauss_newton, GaussNewtonOptions};
/// let mut case = more_garbow_hillstrom(1)?;
/// let start = case.problem.initial_design.clone();
/// let result = gauss_newton(&mut case.problem, start.view(), None,
///     &GaussNewtonOptions::default(), None, None)?;
/// assert!(result.success);
/// # Ok::<(),designopt_core::DesignOptError>(())
/// ```
pub fn more_garbow_hillstrom(number: usize) -> Result<ReferenceMinimum<ResidualBenchmark>> {
    if !(1..=CASES.len()).contains(&number) {
        return Err(DesignOptError::InvalidInput(
            "number must be in [1, 35]".into(),
        ));
    }
    let (name, start, solution, squared_norm) = CASES[number - 1];
    let problem = ResidualBenchmark {
        name,
        initial_design: Array1::from(start.to_vec()),
        number,
    };
    Ok(ReferenceMinimum {
        problem,
        design: Array1::from(solution.to_vec()),
        value: squared_norm / 2.0,
        active_set: &[],
    })
}

// A negative overflow in the exponent would otherwise hide the error by returning zero.
fn checked_exp(exponent: f64) -> f64 {
    if exponent.is_finite() {
        exponent.exp()
    } else {
        f64::NAN
    }
}

// The numbering and names match the table below. Each residual uses a single design row.
fn residuals(number: usize, x: ArrayView1<'_, f64>) -> Array1<f64> {
    let n = x.len();
    let (a, b) = (x[0], x[1]);
    match number {
        1 | 21 => Array1::from_shape_fn(n, |i| {
            if i % 2 == 0 {
                10.0 * (x[i + 1] - x[i].powi(2))
            } else {
                1.0 - x[i - 1]
            }
        }),
        2 => array![
            a - 13.0 + ((5.0 - b) * b - 2.0) * b,
            a - 29.0 + ((b + 1.0) * b - 14.0) * b
        ],
        3 => array![1e4 * a * b - 1.0, (-a).exp() + (-b).exp() - 1.0001],
        4 => array![a - 1e6, b - 2e-6, a * b - 2.0],
        5 => array![
            1.5 - a * (1.0 - b),
            2.25 - a * (1.0 - b * b),
            2.625 - a * (1.0 - b.powi(3))
        ],
        6 => Array1::from_shape_fn(10, |i| {
            let t = (i + 1) as f64;
            2.0 + 2.0 * t - checked_exp(a * t) - checked_exp(b * t)
        }),
        7 => {
            let mut turns = b.atan2(a) / TAU;
            if a < 0.0 && turns < 0.0 {
                turns += 1.0;
            }
            array![
                10.0 * (x[2] - 10.0 * turns),
                10.0 * (a.hypot(b) - 1.0),
                x[2]
            ]
        }
        8 => {
            let y = [
                0.14, 0.18, 0.22, 0.25, 0.29, 0.32, 0.35, 0.39, 0.37, 0.58, 0.73, 0.96, 1.34, 2.1,
                4.39,
            ];
            Array1::from_shape_fn(y.len(), |i| {
                let u = (i + 1) as f64;
                let v = 16.0 - u;
                let denominator = v * b + u.min(v) * x[2];
                if !denominator.is_finite() {
                    return f64::NAN;
                }
                y[i] - a - u / denominator
            })
        }
        9 => {
            let y = [
                0.3989, 0.3521, 0.2420, 0.1295, 0.0540, 0.0175, 0.0044, 0.0009,
            ];
            Array1::from_shape_fn(15, |i| {
                a * checked_exp(-0.5 * b * ((7.0 - i as f64) / 2.0 - x[2]).powi(2))
                    - y[i.abs_diff(7)]
            })
        }
        10 => {
            let y = [
                34780.0, 28610.0, 23650.0, 19630.0, 16370.0, 13720.0, 11540.0, 9744.0, 8261.0,
                7030.0, 6005.0, 5147.0, 4427.0, 3820.0, 3307.0, 2872.0,
            ];
            Array1::from_shape_fn(y.len(), |i| {
                let denominator = 50.0 + 5.0 * i as f64 + x[2];
                if denominator == 0.0 {
                    return f64::NAN;
                }
                a * checked_exp(b / denominator) - y[i]
            })
        }
        11 => Array1::from_shape_fn(99, |i| {
            let t = (i + 1) as f64 / 100.0;
            let y = 25.0 + (-50.0 * t.ln()).powf(2.0 / 3.0);
            let power = (y - b).abs().powf(x[2]);
            if a == 0.0 || !power.is_finite() {
                return f64::NAN;
            }
            checked_exp(-power / a) - t
        }),
        12 => Array1::from_shape_fn(10, |i| {
            let t = (i + 1) as f64 / 10.0;
            (-t * a).exp() - (-t * b).exp() - x[2] * ((-t).exp() - (-10.0 * t).exp())
        }),
        13 | 22 => Array1::from_shape_fn(n, |i| match i % 4 {
            0 => x[i] + 10.0 * x[i + 1],
            1 => 5.0_f64.sqrt() * (x[i + 1] - x[i + 2]),
            2 => (x[i - 1] - 2.0 * x[i]).powi(2),
            _ => 10.0_f64.sqrt() * (x[i - 3] - x[i]).powi(2),
        }),
        14 => array![
            10.0 * (b - a * a),
            1.0 - a,
            90.0_f64.sqrt() * (x[3] - x[2] * x[2]),
            1.0 - x[2],
            10.0_f64.sqrt() * (b + x[3] - 2.0),
            (b - x[3]) / 10.0_f64.sqrt()
        ],
        15 => {
            let y = [
                0.1957, 0.1947, 0.1735, 0.16, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235,
                0.0246,
            ];
            let u = [
                4.0, 2.0, 1.0, 0.5, 0.25, 0.167, 0.125, 0.1, 0.0833, 0.0714, 0.0625,
            ];
            Array1::from_shape_fn(y.len(), |i| {
                let t = u[i];
                let denominator = t * t + t * x[2] + x[3];
                if !denominator.is_finite() {
                    return f64::NAN;
                }
                y[i] - a * (t * t + t * b) / denominator
            })
        }
        16 => Array1::from_shape_fn(20, |i| {
            let t = (i + 1) as f64 / 5.0;
            (a + t * b - t.exp()).powi(2) + (x[2] + x[3] * t.sin() - t.cos()).powi(2)
        }),
        17 => {
            let y = [
                0.844, 0.908, 0.932, 0.936, 0.925, 0.908, 0.881, 0.85, 0.818, 0.784, 0.751, 0.718,
                0.685, 0.658, 0.628, 0.603, 0.58, 0.558, 0.538, 0.522, 0.506, 0.49, 0.478, 0.467,
                0.457, 0.448, 0.438, 0.431, 0.424, 0.42, 0.414, 0.411, 0.406,
            ];
            Array1::from_shape_fn(y.len(), |i| {
                let t = 10.0 * i as f64;
                y[i] - a - b * checked_exp(-t * x[3]) - x[2] * checked_exp(-t * x[4])
            })
        }
        18 => Array1::from_shape_fn(13, |i| {
            let t = (i + 1) as f64 / 10.0;
            let y = (-t).exp() - 5.0 * (-10.0 * t).exp() + 3.0 * (-4.0 * t).exp();
            x[2] * checked_exp(-t * a) - x[3] * checked_exp(-t * b) + x[5] * checked_exp(-t * x[4])
                - y
        }),
        19 => {
            let y = [
                1.366, 1.191, 1.112, 1.013, 0.991, 0.885, 0.831, 0.847, 0.786, 0.725, 0.746, 0.679,
                0.608, 0.655, 0.616, 0.606, 0.602, 0.626, 0.651, 0.724, 0.649, 0.649, 0.694, 0.644,
                0.624, 0.661, 0.612, 0.558, 0.533, 0.495, 0.5, 0.423, 0.395, 0.375, 0.372, 0.391,
                0.396, 0.405, 0.428, 0.429, 0.523, 0.562, 0.607, 0.653, 0.672, 0.708, 0.633, 0.668,
                0.645, 0.632, 0.591, 0.559, 0.597, 0.625, 0.739, 0.71, 0.729, 0.72, 0.636, 0.581,
                0.428, 0.292, 0.162, 0.098, 0.054,
            ];
            Array1::from_shape_fn(y.len(), |i| {
                let t = i as f64 / 10.0;
                let mut fit = a * checked_exp(-t * x[4]);
                for j in 1..4 {
                    fit += x[j] * checked_exp(-x[4 + j] * (t - x[7 + j]).powi(2));
                }
                y[i] - fit
            })
        }
        20 => Array1::from_shape_fn(31, |i| match i {
            29 => a,
            30 => b - a * a - 1.0,
            _ => {
                let t = (i + 1) as f64 / 29.0;
                let mut polynomial = x[n - 1];
                let mut derivative = 0.0;
                for &coefficient in x.iter().rev().skip(1) {
                    derivative = derivative * t + polynomial;
                    polynomial = polynomial * t + coefficient;
                }
                derivative - polynomial.powi(2) - 1.0
            }
        }),
        23 => Array1::from_shape_fn(n + 1, |i| {
            if i == n {
                x.dot(&x) - 0.25
            } else {
                1e-5_f64.sqrt() * (x[i] - 1.0)
            }
        }),
        24 => Array1::from_shape_fn(2 * n, |i| {
            let weight = 1e-5_f64.sqrt();
            if i == 0 {
                a - 0.2
            } else if i < n {
                weight
                    * ((x[i - 1] / 10.0).exp() + (x[i] / 10.0).exp()
                        - (i as f64 / 10.0).exp()
                        - ((i + 1) as f64 / 10.0).exp())
            } else if i < 2 * n - 1 {
                weight * ((x[i - n + 1] / 10.0).exp() - (-0.1_f64).exp())
            } else {
                (0..n).map(|j| (n - j) as f64 * x[j].powi(2)).sum::<f64>() - 1.0
            }
        }),
        25 => {
            let weighted = (0..n).map(|j| (j + 1) as f64 * (x[j] - 1.0)).sum::<f64>();
            Array1::from_shape_fn(n + 2, |i| {
                if i < n {
                    x[i] - 1.0
                } else if i == n {
                    weighted
                } else {
                    weighted.powi(2)
                }
            })
        }
        26 => {
            let defect = x.iter().map(|v| 1.0 - v.cos()).sum::<f64>();
            Array1::from_shape_fn(n, |i| {
                defect + (i + 1) as f64 * (1.0 - x[i].cos()) - x[i].sin()
            })
        }
        27 => Array1::from_shape_fn(n, |i| {
            if i + 1 == n {
                x.product() - 1.0
            } else {
                x[i] + x.sum() - (n + 1) as f64
            }
        }),
        28 | 29 => {
            let h = 1.0 / (n + 1) as f64;
            let position = |i: usize| h * (i + 1) as f64;
            let cubic = |i: usize| (x[i] + position(i) + 1.0).powi(3);
            Array1::from_shape_fn(n, |i| {
                if number == 28 {
                    let left = if i == 0 { 0.0 } else { x[i - 1] };
                    let right = x.get(i + 1).copied().unwrap_or(0.0);
                    2.0 * x[i] - left - right + h * h * cubic(i) / 2.0
                } else {
                    let t = position(i);
                    let integral = (0..n)
                        .map(|j| {
                            let u = position(j);
                            cubic(j) * (t.min(u) - t * u)
                        })
                        .sum::<f64>();
                    x[i] + h * integral / 2.0
                }
            })
        }
        30 => Array1::from_shape_fn(n, |i| {
            let left = if i == 0 { 0.0 } else { x[i - 1] };
            let right = x.get(i + 1).copied().unwrap_or(0.0);
            (3.0 - 2.0 * x[i]) * x[i] - left - 2.0 * right + 1.0
        }),
        31 => Array1::from_shape_fn(n, |i| {
            let neighbors = (i.saturating_sub(5)..n.min(i + 2))
                .filter(|&j| j != i)
                .map(|j| x[j] * (1.0 + x[j]))
                .sum::<f64>();
            x[i] * (2.0 + 5.0 * x[i].powi(2)) + 1.0 - neighbors
        }),
        32 => Array1::from_shape_fn(10, |i| {
            x.get(i).copied().unwrap_or(0.0) - 2.0 * x.sum() / 10.0 - 1.0
        }),
        33 | 34 => {
            let skip = usize::from(number == 34);
            let weighted = (skip..n - skip).map(|j| (j + 1) as f64 * x[j]).sum::<f64>();
            Array1::from_shape_fn(10, |i| {
                if number == 34 && (i == 0 || i == 9) {
                    -1.0
                } else {
                    (i + 1 - skip) as f64 * weighted - 1.0
                }
            })
        }
        35 => {
            // Chebyquad subtracts the integral of each shifted Chebyshev polynomial.
            let mut residual = Array1::<f64>::zeros(n);
            for &v in x {
                let u = 2.0 * v - 1.0;
                let (mut previous, mut current) = (1.0, u);
                for value in &mut residual {
                    *value += current;
                    (previous, current) = (current, 2.0 * u * current - previous);
                }
            }
            for (i, r) in residual.iter_mut().enumerate() {
                *r /= n as f64;
                if i % 2 == 1 {
                    *r -= 1.0 / (1.0 - ((i + 1) as f64).powi(2));
                }
            }
            residual
        }
        _ => unreachable!("the public constructor checks the problem number"),
    }
}

// Name, start, reference coordinates and published sum of squares.
type Case = (&'static str, &'static [f64], &'static [f64], f64);
const CASES: &[Case] = &[
    ("Rosenbrock", &[-1.2, 1.0], &[1.0, 1.0], 0.0),
    ("Freudenstein and Roth", &[0.5, -2.0], &[5.0, 4.0], 0.0),
    (
        "Powell badly scaled",
        &[0.0, 1.0],
        &[1.0981593296998988e-05, 9.10614673986585],
        0.0,
    ),
    ("Brown badly scaled", &[1.0, 1.0], &[1000000.0, 2e-06], 0.0),
    ("Beale", &[1.0, 1.0], &[3.0, 0.5], 0.0),
    (
        "Jennrich and Sampson",
        &[0.3, 0.4],
        &[0.257825213670364, 0.257825213670364],
        124.362,
    ),
    ("Helical valley", &[-1.0, 0.0, 0.0], &[1.0, 0.0, 0.0], 0.0),
    (
        "Bard",
        &[1.0, 1.0, 1.0],
        &[0.08241055974978899, 1.1330360920297227, 2.343695178642536],
        0.00821487,
    ),
    (
        "Gaussian",
        &[0.4, 1.0, 0.0],
        &[0.39895613783875666, 1.0000190844878056, 0.0],
        1.12793e-08,
    ),
    (
        "Meyer",
        &[0.02, 4000.0, 250.0],
        &[0.005609636470904182, 6181.346346304789, 345.2236346247567],
        87.9458,
    ),
    (
        "Gulf research and development",
        &[5.0, 2.5, 0.15],
        &[50.0, 25.0, 1.5],
        0.0,
    ),
    (
        "Box three-dimensional",
        &[0.0, 10.0, 20.0],
        &[1.0, 10.0, 1.0],
        0.0,
    ),
    (
        "Powell singular",
        &[3.0, -1.0, 0.0, 1.0],
        &[0.0, 0.0, 0.0, 0.0],
        0.0,
    ),
    (
        "Wood",
        &[-3.0, -1.0, -3.0, -1.0],
        &[1.0, 1.0, 1.0, 1.0],
        0.0,
    ),
    (
        "Kowalik and Osborne",
        &[0.25, 0.39, 0.415, 0.39],
        &[
            0.1928069345790379,
            0.19128232873436715,
            0.12305650692632093,
            0.13606233068379492,
        ],
        0.000307505,
    ),
    (
        "Brown and Dennis",
        &[25.0, 5.0, -5.0, -1.0],
        &[
            -11.594439904762163,
            13.203630051207204,
            -0.40343948817685954,
            0.23677877445573628,
        ],
        85822.2,
    ),
    (
        "Osborne 1",
        &[0.5, 1.5, -1.0, 0.01, 0.02],
        &[
            0.37541005210695205,
            1.935846912712368,
            -1.464687136613424,
            0.012867534640057292,
            0.02212269966167262,
        ],
        5.46489e-05,
    ),
    (
        "Biggs EXP6",
        &[1.0, 2.0, 1.0, 1.0, 1.0, 1.0],
        &[1.0, 10.0, 1.0, 5.0, 4.0, 3.0],
        0.0,
    ),
    (
        "Osborne 2",
        &[1.3, 0.65, 0.65, 0.7, 0.6, 3.0, 5.0, 7.0, 2.0, 4.5, 5.5],
        &[
            1.3099771546273007,
            0.4315537946029889,
            0.6336616989607241,
            0.5994305347859162,
            0.7541832263280114,
            0.9042885798596338,
            1.3658118352370279,
            4.823698817227157,
            2.3986848661317546,
            4.568874597667672,
            5.6753414705806415,
        ],
        0.0401377,
    ),
    (
        "Watson",
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        &[
            -0.01572508640145847,
            1.0124348693691099,
            -0.23299162595673792,
            1.2604300877996093,
            -1.513728922722281,
            0.9929964324311352,
        ],
        0.00228767,
    ),
    (
        "Extended Rosenbrock",
        &[-1.2, 1.0, -1.2, 1.0, -1.2, 1.0, -1.2, 1.0],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        0.0,
    ),
    (
        "Extended Powell singular",
        &[3.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0],
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        0.0,
    ),
    (
        "Penalty I",
        &[1.0, 2.0, 3.0, 4.0],
        &[
            0.2500074995875379,
            0.2500074995875379,
            0.2500074995875379,
            0.2500074995875379,
        ],
        2.24997e-05,
    ),
    (
        "Penalty II",
        &[0.5, 0.5, 0.5, 0.5],
        &[
            0.1999993333503804,
            0.1913167009927683,
            0.48010148533261826,
            0.5188454043902142,
        ],
        9.37629e-06,
    ),
    (
        "Variably dimensioned",
        &[0.75, 0.5, 0.25, 0.0],
        &[1.0, 1.0, 1.0, 1.0],
        0.0,
    ),
    (
        "Trigonometric",
        &[0.25, 0.25, 0.25, 0.25],
        &[0.0, 0.0, 0.0, 0.0],
        0.0,
    ),
    (
        "Brown almost-linear",
        &[0.5, 0.5, 0.5, 0.5],
        &[1.0, 1.0, 1.0, 1.0],
        0.0,
    ),
    (
        "Discrete boundary value",
        &[-0.16, -0.24, -0.24, -0.16],
        &[
            -0.0876485785313045,
            -0.1477703373755027,
            -0.16862019227230718,
            -0.13081644963523906,
        ],
        0.0,
    ),
    (
        "Discrete integral equation",
        &[-0.16, -0.24, -0.24, -0.16],
        &[
            -0.0876485785313045,
            -0.1477703373755027,
            -0.16862019227230718,
            -0.13081644963523906,
        ],
        0.0,
    ),
    (
        "Broyden tridiagonal",
        &[-1.0, -1.0, -1.0, -1.0],
        &[
            -0.5545767268878384,
            -0.6394204363373857,
            -0.5907007854680518,
            -0.41526837798595817,
        ],
        0.0,
    ),
    (
        "Broyden banded",
        &[-1.0, -1.0, -1.0, -1.0],
        &[
            -0.4283028280151308,
            -0.4765928135144501,
            -0.5201429526416614,
            -0.5201429526416614,
        ],
        0.0,
    ),
    (
        "Linear full rank",
        &[1.0, 1.0, 1.0, 1.0],
        &[-1.0, -1.0, -1.0, -1.0],
        6.0,
    ),
    (
        "Linear rank one",
        &[1.0, 1.0, 1.0, 1.0],
        &[0.14285714285714285, 0.0, 0.0, 0.0],
        2.142857142857143,
    ),
    (
        "Linear rank one with zero columns and rows",
        &[1.0, 1.0, 1.0, 1.0],
        &[0.0, 0.08823529411764706, 0.0, 0.0],
        3.6470588235294117,
    ),
    (
        "Chebyquad",
        &[0.2, 0.4, 0.6, 0.8],
        &[
            0.1026727638541169,
            0.40620376295746,
            0.5937962370425399,
            0.8973272361458831,
        ],
        0.0,
    ),
];
