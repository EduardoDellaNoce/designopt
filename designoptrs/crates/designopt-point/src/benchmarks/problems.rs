//! Scalar benchmarks and quadratic programs with reference solutions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::PI;

use designopt_core::{DesignOptError, Result};
use nalgebra::SMatrix;
use ndarray::{Array1, Array2, ArrayView1, array};

use crate::PointBounds;
use crate::constrained::ConstraintResiduals;
use crate::programming::{LinearConstraints, ProgramBounds, QuadraticProgram};

const INF: f64 = f64::INFINITY;

/// One reference solution of a minimization problem.
///
/// The active set consists of constraints and bounds that hold with equality.
/// An active constraint can have a zero multiplier. Another minimizer can have
/// a different active set.
#[derive(Clone, Debug)]
pub struct ReferenceMinimum<T> {
    /// Problem in the format of its solver.
    pub problem: T,
    /// Reference coordinates in variable order.
    pub design: Array1<f64>,
    /// Reference objective at the solution, in the units of the problem.
    pub value: f64,
    /// Tight bounds and inequalities, numbered from one. `lower1` and `upper1`
    /// refer to variable one. `g1` is the first inequality, with linear rows first.
    /// All equalities are active by definition.
    pub active_set: &'static [&'static str],
}

/// A scalar benchmark with the original start, bounds and constraint data.
///
/// Use [`Self::objective`] for the scalar cost and [`Self::evaluate_constraints`]
/// for all constraint residuals. The latter already includes the linear rows.
///
/// # Examples
///
/// ```
/// use designopt_point::benchmarks::hock_schittkowski;
/// let case = hock_schittkowski(12)?;
/// let problem = &case.problem;
/// let point = case.design.view();
/// assert_eq!(problem.objective(point)?, -30.0);
/// assert_eq!(problem.evaluate_constraints(point)?.violation(), 0.0);
/// # Ok::<(),designopt_core::DesignOptError>(())
/// ```
#[derive(Clone, Debug)]
pub struct ScalarBenchmark {
    /// Name of the selected problem.
    pub name: String,
    /// Initial design inside the box. It may violate constraints.
    pub initial_design: Array1<f64>,
    /// Variable intervals, with outward infinities for missing bounds.
    pub bounds: PointBounds,
    /// Zero-based indices of integer coordinates.
    pub integer_variables: Vec<usize>,
    /// Linear inequalities and equalities, with zero rows for missing families.
    pub linear_constraints: LinearConstraints,
    dimension: usize,
    cost: fn(ArrayView1<'_, f64>) -> f64,
    inequality: fn(ArrayView1<'_, f64>) -> Vec<f64>,
    equality: fn(ArrayView1<'_, f64>) -> Vec<f64>,
}

impl ScalarBenchmark {
    fn new(
        name: String,
        initial_design: Array1<f64>,
        cost: fn(ArrayView1<'_, f64>) -> f64,
    ) -> Result<Self> {
        let dimension = initial_design.len();
        Ok(Self {
            name,
            initial_design,
            bounds: PointBounds::unbounded(dimension)?,
            integer_variables: vec![],
            linear_constraints: LinearConstraints::empty(dimension),
            dimension,
            cost,
            inequality: |_| vec![],
            equality: |_| vec![],
        })
    }

    fn validate(&self, x: ArrayView1<'_, f64>) -> Result<()> {
        if x.len() != self.dimension || x.iter().any(|v| !v.is_finite()) {
            return Err(DesignOptError::InvalidInput(format!(
                "{} requires {} finite coordinates",
                self.name, self.dimension
            )));
        }
        Ok(())
    }

    /// Return the scalar cost of one finite design of the problem width.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid rows and `Numerical` for a nonfinite cost.
    pub fn objective(&self, x: ArrayView1<'_, f64>) -> Result<f64> {
        self.validate(x)?;
        let value = (self.cost)(x);
        if !value.is_finite() {
            return Err(DesignOptError::Numerical(
                "benchmark cost is out of range".into(),
            ));
        }
        Ok(value)
    }

    /// Return all inequality and equality residuals of one finite design.
    ///
    /// Within each family linear rows precede nonlinear rows. A nonpositive
    /// inequality and a zero equality satisfy their respective constraints.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a wrong width, nonfinite coordinates or
    /// invalid coefficient data. A nonfinite residual returns `Numerical`.
    pub fn evaluate_constraints(&self, x: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        self.validate(x)?;
        let linear = &self.linear_constraints;
        linear.validate(self.dimension)?;
        let mut inequality = (linear.inequality_matrix.dot(&x) - &linear.inequality_rhs).to_vec();
        let mut equality = (linear.equality_matrix.dot(&x) - &linear.equality_rhs).to_vec();
        inequality.extend((self.inequality)(x));
        equality.extend((self.equality)(x));
        if inequality.iter().chain(&equality).any(|v| !v.is_finite()) {
            return Err(DesignOptError::Numerical(
                "benchmark constraint is out of range".into(),
            ));
        }
        ConstraintResiduals::new(inequality.into(), equality.into())
    }

    fn solution(
        self,
        design: Array1<f64>,
        value: f64,
        active_set: &'static [&'static str],
    ) -> ReferenceMinimum<Self> {
        ReferenceMinimum {
            problem: self,
            design,
            value,
            active_set,
        }
    }
}

fn inequalities(matrix: Array2<f64>, rhs: Array1<f64>) -> LinearConstraints {
    let dimension = matrix.ncols();
    LinearConstraints {
        inequality_matrix: matrix,
        inequality_rhs: rhs,
        ..LinearConstraints::empty(dimension)
    }
}

fn equalities(matrix: Array2<f64>, rhs: Array1<f64>) -> LinearConstraints {
    let dimension = matrix.ncols();
    LinearConstraints {
        equality_matrix: matrix,
        equality_rhs: rhs,
        ..LinearConstraints::empty(dimension)
    }
}

/// Return the start, constraints and a known minimum of a Hock-Schittkowski problem.
///
/// The numbers and reference values follow Hock and Schittkowski (1981),
/// [chapter IV](https://doi.org/10.1007/978-3-642-48320-2_4).
/// The designs for HS71, HS72, HS100 and HS106 refine the rounded published values.
/// HS30 uses the exterior of the unit disk, as in the CUTEst HS30 definition.
///
/// # Errors
///
/// Returns `InvalidInput` unless `number` is 1, 3 to 10, 12, 14, 15, 18, 22,
/// 24, 26, 28 to 30, 37, 71, 72, 76, 100 or 106.
pub fn hock_schittkowski(number: usize) -> Result<ReferenceMinimum<ScalarBenchmark>> {
    let case = |start, cost: fn(ArrayView1<'_, f64>) -> f64| {
        ScalarBenchmark::new(format!("HS{number}"), start, cost)
    };
    let r3 = 3.0_f64.sqrt();
    let r7 = 7.0_f64.sqrt();
    let r43 = 43.0_f64.sqrt();
    Ok(match number {
        1 | 15 => {
            let mut p = case(array![-2.0, 1.0], |x| {
                100.0 * (x[1] - x[0].powi(2)).powi(2) + (1.0 - x[0]).powi(2)
            })?;
            if number == 1 {
                p.bounds = PointBounds::new(array![-INF, -1.5], array![INF, INF])?;
                p.solution(array![1.0, 1.0], 0.0, &[])
            } else {
                p.bounds = PointBounds::new(array![-INF, -INF], array![0.5, INF])?;
                p.inequality = |x| vec![1.0 - x[0] * x[1], -x[0] - x[1].powi(2)];
                p.solution(array![0.5, 2.0], 306.5, &["upper1", "g1"])
            }
        }
        3 => {
            let mut p = case(array![10.0, 1.0], |x| x[1] + 1e-5 * (x[1] - x[0]).powi(2))?;
            p.bounds = PointBounds::new(array![-INF, 0.0], array![INF, INF])?;
            p.solution(array![0.0, 0.0], 0.0, &["lower2"])
        }
        4 => {
            let mut p = case(array![1.125, 0.125], |x| (x[0] + 1.0).powi(3) / 3.0 + x[1])?;
            p.bounds = PointBounds::new(array![1.0, 0.0], array![INF, INF])?;
            p.solution(array![1.0, 0.0], 8.0 / 3.0, &["lower1", "lower2"])
        }
        5 => {
            let mut p = case(array![0.0, 0.0], |x| {
                (x[0] + x[1]).sin() + (x[0] - x[1]).powi(2) - 1.5 * x[0] + 2.5 * x[1] + 1.0
            })?;
            p.bounds = PointBounds::new(array![-1.5, -3.0], array![4.0, 3.0])?;
            p.solution(
                array![0.5 - PI / 3.0, -0.5 - PI / 3.0],
                -r3 / 2.0 - PI / 3.0,
                &[],
            )
        }
        6 => {
            let mut p = case(array![-1.2, 1.0], |x| (1.0 - x[0]).powi(2))?;
            p.equality = |x| vec![10.0 * (x[1] - x[0].powi(2))];
            p.solution(array![1.0, 1.0], 0.0, &[])
        }
        7 => {
            let mut p = case(array![2.0, 2.0], |x| x[0].powi(2).ln_1p() - x[1])?;
            p.equality = |x| vec![(1.0 + x[0].powi(2)).powi(2) + x[1].powi(2) - 4.0];
            p.solution(array![0.0, r3], -r3, &[])
        }
        8 => {
            let mut p = case(array![2.0, 1.0], |_| -1.0)?;
            p.equality = |x| vec![x.dot(&x) - 25.0, x[0] * x[1] - 9.0];
            p.solution(array![(r43 + r7) / 2.0, (r43 - r7) / 2.0], -1.0, &[])
        }
        9 => {
            let mut p = case(array![0.0, 0.0], |x| {
                (PI * x[0] / 12.0).sin() * (PI * x[1] / 16.0).cos()
            })?;
            p.linear_constraints = equalities(array![[4.0, -3.0]], array![0.0]);
            p.solution(array![-3.0, -4.0], -0.5, &[])
        }
        10 => {
            let mut p = case(array![-10.0, 10.0], |x| x[0] - x[1])?;
            p.inequality = |x| vec![3.0 * x[0].powi(2) - 2.0 * x[0] * x[1] + x[1].powi(2) - 1.0];
            p.solution(array![0.0, 1.0], -1.0, &["g1"])
        }
        12 => {
            let mut p = case(array![0.0, 0.0], |x| {
                x[0].powi(2) / 2.0 + x[1].powi(2) - x[0] * x[1] - 7.0 * (x[0] + x[1])
            })?;
            p.inequality = |x| vec![4.0 * x[0].powi(2) + x[1].powi(2) - 25.0];
            p.solution(array![2.0, 3.0], -30.0, &["g1"])
        }
        14 | 22 => {
            let mut p = case(array![2.0, 2.0], |x| {
                (x[0] - 2.0).powi(2) + (x[1] - 1.0).powi(2)
            })?;
            if number == 14 {
                p.inequality = |x| vec![x[0].powi(2) / 4.0 + x[1].powi(2) - 1.0];
                p.linear_constraints = equalities(array![[1.0, -2.0]], array![-1.0]);
                p.solution(
                    array![(r7 - 1.0) / 2.0, (r7 + 1.0) / 4.0],
                    9.0 - 23.0 * r7 / 8.0,
                    &["g1"],
                )
            } else {
                p.linear_constraints = inequalities(array![[1.0, 1.0]], array![2.0]);
                p.inequality = |x| vec![x[0].powi(2) - x[1]];
                p.solution(array![1.0, 1.0], 1.0, &["g1", "g2"])
            }
        }
        18 => {
            let mut p = case(array![2.0, 2.0], |x| x[0].powi(2) / 100.0 + x[1].powi(2))?;
            p.bounds = PointBounds::new(array![2.0, 0.0], array![50.0, 50.0])?;
            p.inequality = |x| vec![25.0 - x[0] * x[1], 25.0 - x.dot(&x)];
            p.solution(array![250.0_f64.sqrt(), 2.5_f64.sqrt()], 5.0, &["g1"])
        }
        24 => {
            let mut p = case(array![1.0, 0.5], |x| {
                ((x[0] - 3.0).powi(2) - 9.0) * x[1].powi(3) / (27.0 * 3.0_f64.sqrt())
            })?;
            p.bounds = PointBounds::new(array![0.0, 0.0], array![INF, INF])?;
            p.linear_constraints = inequalities(
                array![[-1.0 / r3, 1.0], [-1.0, -r3], [1.0, r3]],
                array![0.0, 0.0, 6.0],
            );
            p.solution(array![3.0, r3], -1.0, &["g1", "g3"])
        }
        26 => {
            let mut p = case(array![-2.6, 2.0, 2.0], |x| {
                (x[0] - x[1]).powi(2) + (x[1] - x[2]).powi(4)
            })?;
            p.equality = |x| vec![(1.0 + x[1].powi(2)) * x[0] + x[2].powi(4) - 3.0];
            p.solution(array![1.0, 1.0, 1.0], 0.0, &[])
        }
        28 => {
            let mut p = case(array![-4.0, 1.0, 1.0], |x| {
                (x[0] + x[1]).powi(2) + (x[1] + x[2]).powi(2)
            })?;
            p.linear_constraints = equalities(array![[1.0, 2.0, 3.0]], array![1.0]);
            p.solution(array![0.5, -0.5, 0.5], 0.0, &[])
        }
        29 => {
            let mut p = case(array![1.0, 1.0, 1.0], |x| -x.product())?;
            p.inequality = |x| vec![x[0].powi(2) + 2.0 * x[1].powi(2) + 4.0 * x[2].powi(2) - 48.0];
            p.solution(
                array![4.0, 8.0_f64.sqrt(), 2.0],
                -16.0 * 2.0_f64.sqrt(),
                &["g1"],
            )
        }
        30 => {
            let mut p = case(array![1.0, 1.0, 1.0], |x| x.dot(&x))?;
            p.bounds = PointBounds::new(array![1.0, -10.0, -10.0], array![10.0, 10.0, 10.0])?;
            p.inequality = |x| vec![1.0 - x[0].powi(2) - x[1].powi(2)];
            p.solution(array![1.0, 0.0, 0.0], 1.0, &["lower1", "g1"])
        }
        37 => {
            let mut p = case(array![10.0, 10.0, 10.0], |x| -x.product())?;
            p.bounds = PointBounds::new(array![0.0, 0.0, 0.0], array![42.0, 42.0, 42.0])?;
            p.linear_constraints = inequalities(
                array![[1.0, 2.0, 2.0], [-1.0, -2.0, -2.0]],
                array![72.0, 0.0],
            );
            p.solution(array![24.0, 12.0, 12.0], -3456.0, &["g1"])
        }
        71 => {
            let mut p = case(array![1.0, 5.0, 5.0, 1.0], |x| {
                x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]
            })?;
            p.bounds = PointBounds::new(Array1::ones(4), Array1::from_elem(4, 5.0))?;
            p.inequality = |x| vec![25.0 - x.product()];
            p.equality = |x| vec![x.dot(&x) - 40.0];
            p.solution(
                array![
                    1.0,
                    4.742999637264417,
                    3.821149984184874,
                    1.3794082931726723
                ],
                17.014017289156303,
                &["lower1", "g1"],
            )
        }
        72 => {
            let mut p = case(array![1.0, 1.0, 1.0, 1.0], |x| 1.0 + x.sum())?;
            p.bounds = PointBounds::new(Array1::from_elem(4, 0.001), array![4e5, 3e5, 2e5, 1e5])?;
            p.inequality = |x| {
                vec![
                    4.0 / x[0] + 2.25 / x[1] + 1.0 / x[2] + 0.25 / x[3] - 0.0401,
                    0.16 / x[0] + 0.36 / x[1] + 0.64 / x[2] + 0.64 / x[3] - 0.010085,
                ]
            };
            p.solution(
                array![
                    193.40742727194635,
                    179.54707603227456,
                    185.01806335815152,
                    168.70679112724054
                ],
                727.6793577896129,
                &["g1", "g2"],
            )
        }
        76 => {
            let mut p = case(array![0.5, 0.5, 0.5, 0.5], |x| {
                let (a, b, c, d) = (x[0], x[1], x[2], x[3]);
                a * a + 0.5 * b * b + c * c + 0.5 * d * d - a * c + c * d - a - 3.0 * b + c - d
            })?;
            p.bounds = PointBounds::new(Array1::zeros(4), Array1::from_elem(4, INF))?;
            p.linear_constraints = inequalities(
                array![
                    [1.0, 2.0, 1.0, 1.0],
                    [3.0, 1.0, 2.0, -1.0],
                    [0.0, -1.0, -4.0, 0.0]
                ],
                array![5.0, 4.0, -1.5],
            );
            p.solution(
                array![3.0 / 11.0, 23.0 / 11.0, 0.0, 6.0 / 11.0],
                -103.0 / 22.0,
                &["lower3", "g1"],
            )
        }
        100 => {
            let mut p = case(array![1.0, 2.0, 0.0, 4.0, 0.0, 1.0, 1.0], |x| {
                let (a, b, c, d, e, f, g) = (x[0], x[1], x[2], x[3], x[4], x[5], x[6]);
                (a - 10.0).powi(2)
                    + 5.0 * (b - 12.0).powi(2)
                    + c.powi(4)
                    + 3.0 * (d - 11.0).powi(2)
                    + 10.0 * e.powi(6)
                    + 7.0 * f * f
                    + g.powi(4)
                    - 4.0 * f * g
                    - 10.0 * f
                    - 8.0 * g
            })?;
            p.inequality = |x| {
                let (a, b, c, d, e, f, g) = (x[0], x[1], x[2], x[3], x[4], x[5], x[6]);
                vec![
                    2.0 * a * a + 3.0 * b.powi(4) + c + 4.0 * d * d + 5.0 * e - 127.0,
                    7.0 * a + 3.0 * b + 10.0 * c * c + d - e - 282.0,
                    23.0 * a + b * b + 6.0 * f * f - 8.0 * g - 196.0,
                    4.0 * a * a + b * b - 3.0 * a * b + 2.0 * c * c + 5.0 * f - 11.0 * g,
                ]
            };
            p.solution(
                array![
                    2.33049937287957,
                    1.9513723728968888,
                    -0.47754139238887167,
                    4.365726233655811,
                    -0.6244869705268175,
                    1.0381310186079584,
                    1.5942267116118685
                ],
                680.630057374402,
                &["g1", "g4"],
            )
        }
        106 => {
            let mut p = case(
                array![5000.0, 5000.0, 5000.0, 200.0, 350.0, 150.0, 225.0, 425.0],
                |x| x[0] + x[1] + x[2],
            )?;
            p.bounds = PointBounds::new(
                array![100.0, 1000.0, 1000.0, 10.0, 10.0, 10.0, 10.0, 10.0],
                array![
                    10000.0, 10000.0, 10000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0
                ],
            )?;
            p.linear_constraints = inequalities(
                array![
                    [0.0, 0.0, 0.0, 0.0025, 0.0, 0.0025, 0.0, 0.0],
                    [0.0, 0.0, 0.0, -0.0025, 0.0025, 0.0, 0.0025, 0.0],
                    [0.0, 0.0, 0.0, 0.0, -0.01, 0.0, 0.0, 0.01]
                ],
                Array1::ones(3),
            );
            p.inequality = |x| {
                let (a, b, c, d, e, f, g, h) = (x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
                vec![
                    833.3325 * d - 83333.33 - a * (f - 100.0),
                    1250.0 * (e - d) - b * (g - d),
                    1250000.0 - 2500.0 * e - c * (h - e),
                ]
            };
            p.solution(
                array![
                    579.3066937011137,
                    1359.9706607000041,
                    5109.970660700004,
                    182.01770080912587,
                    295.6011735719998,
                    217.98229919087413,
                    286.41652723712605,
                    395.6011735719998
                ],
                7049.248015101122,
                &["g1", "g2", "g3", "g4", "g5", "g6"],
            )
        }
        _ => {
            return Err(DesignOptError::InvalidInput(
                "number outside the Hock-Schittkowski selection".into(),
            ));
        }
    })
}

/// Return a small convex program from the Maros-Mészáros collection.
///
/// The matrices are half the Hessians in the [HS21, HS35 and HS51
/// data](https://github.com/ralna/maros-meszaros). Values include the constant
/// offsets and follow Hock and Schittkowski (1981), problems 21, 35 and 51.
///
/// # Errors
///
/// Returns `InvalidInput` for any other name.
pub fn maros_meszaros(name: &str) -> Result<ReferenceMinimum<QuadraticProgram>> {
    let case = match name {
        "HS21" => ReferenceMinimum {
            problem: QuadraticProgram {
                quadratic: array![[0.01, 0.0], [0.0, 1.0]],
                linear: array![0.0, 0.0],
                constant: -100.0,
                bounds: ProgramBounds::new(array![2.0, -50.0], array![50.0, 50.0])?,
                constraints: inequalities(array![[-10.0, 1.0]], array![-10.0]),
            },
            design: array![2.0, 0.0],
            value: -99.96,
            active_set: &["lower1"],
        },
        "HS35" => ReferenceMinimum {
            problem: QuadraticProgram {
                quadratic: array![[2.0, 1.0, 1.0], [1.0, 2.0, 0.0], [1.0, 0.0, 1.0]],
                linear: array![-8.0, -6.0, -4.0],
                constant: 9.0,
                bounds: ProgramBounds::new(array![0.0, 0.0, 0.0], array![INF, INF, INF])?,
                constraints: inequalities(array![[1.0, 1.0, 2.0]], array![3.0]),
            },
            design: array![4.0 / 3.0, 7.0 / 9.0, 4.0 / 9.0],
            value: 1.0 / 9.0,
            active_set: &["g1"],
        },
        "HS51" => ReferenceMinimum {
            problem: QuadraticProgram {
                quadratic: array![
                    [1.0, -1.0, 0.0, 0.0, 0.0],
                    [-1.0, 2.0, 1.0, 0.0, 0.0],
                    [0.0, 1.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0]
                ],
                linear: array![0.0, -4.0, -4.0, -2.0, -2.0],
                constant: 6.0,
                bounds: ProgramBounds::unbounded(5)?,
                constraints: equalities(
                    array![
                        [1.0, 3.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 1.0, -2.0],
                        [0.0, 1.0, 0.0, 0.0, -1.0]
                    ],
                    array![4.0, 0.0, 0.0],
                ),
            },
            design: Array1::ones(5),
            value: 0.0,
            active_set: &[],
        },
        _ => {
            return Err(DesignOptError::InvalidInput(
                "name must be HS21, HS35 or HS51".into(),
            ));
        }
    };
    case.problem.validate()?;
    Ok(case)
}

/// Return the mixed-integer linear problem with cost `-1.25 x - y`.
///
/// For integer x in {0, 1, 2} the maximum y is respectively 4, 3 or 1.5.
/// The minimum is -4.25 at (1, 3).
pub fn mixed_integer_linear() -> Result<ReferenceMinimum<ScalarBenchmark>> {
    let mut p = ScalarBenchmark::new("Integer capacity".into(), array![0.0, 0.0], |x| {
        -1.25 * x[0] - x[1]
    })?;
    p.bounds = PointBounds::new(array![0.0, 0.0], array![2.0, 4.0])?;
    p.integer_variables = vec![0];
    p.linear_constraints = inequalities(array![[3.0, 2.0]], array![9.0]);
    Ok(p.solution(array![1.0, 3.0], -4.25, &["g1"]))
}

/// Return the mixed-integer nonlinear problem with cost `-x - y`.
///
/// For integer x in {0, 1, 2} the quarter disk limits y to 2, sqrt(3) or 0.
/// The minimum is -1 - sqrt(3) at (1, sqrt(3)).
pub fn mixed_integer_nonlinear() -> Result<ReferenceMinimum<ScalarBenchmark>> {
    let mut p = ScalarBenchmark::new("Integer quarter disk".into(), array![0.0, 0.0], |x| {
        -x[0] - x[1]
    })?;
    p.bounds = PointBounds::new(array![0.0, 0.0], array![2.0, 2.0])?;
    p.integer_variables = vec![0];
    p.inequality = |x| vec![x.dot(&x) - 4.0];
    Ok(p.solution(array![1.0, 3.0_f64.sqrt()], -1.0 - 3.0_f64.sqrt(), &["g1"]))
}

/// Return the minimum enclosing ball in center and radius coordinates.
///
/// The second-order cone constraints require the radius to cover (0, 0), (4, 0)
/// and (2, 1), in that order. The first pair forces a radius of at least two.
/// Its midpoint with radius two covers all three points.
pub fn minimum_enclosing_ball() -> Result<ReferenceMinimum<ScalarBenchmark>> {
    let mut p = ScalarBenchmark::new(
        "Minimum enclosing ball".into(),
        array![1.0, 1.0, 4.0],
        |x| x[2],
    )?;
    p.bounds = PointBounds::new(array![-INF, -INF, 0.0], array![INF, INF, INF])?;
    p.inequality = |x| {
        vec![
            x[0].hypot(x[1]) - x[2],
            (x[0] - 4.0).hypot(x[1]) - x[2],
            (x[0] - 2.0).hypot(x[1] - 1.0) - x[2],
        ]
    };
    Ok(p.solution(array![2.0, 0.0, 2.0], 2.0, &["g1", "g2"]))
}

/// Return a semidefinite program minimizing the negative theta of the five-cycle.
///
/// The upper triangle of a symmetric matrix X is stored in row order. The
/// equations fix the trace at one and each edge entry at zero. The inequality
/// requires a nonnegative minimum eigenvalue. The maximum sum of entries is
/// sqrt(5) by Lovász (1979), *On the Shannon capacity of a graph*.
pub fn lovasz_theta_cycle() -> Result<ReferenceMinimum<ScalarBenchmark>> {
    const DIAGONAL: [usize; 5] = [0, 5, 9, 12, 14];
    let mut equations = Array2::zeros((6, 15));
    let mut start = Array1::zeros(15);
    let mut solution = Array1::from_elem(15, (5.0_f64.sqrt() - 1.0) / 10.0);
    for i in DIAGONAL {
        start[i] = 0.2;
        solution[i] = 0.2;
        equations[[0, i]] = 1.0;
    }
    for (row, i) in [1, 4, 6, 10, 13].into_iter().enumerate() {
        equations[[row + 1, i]] = 1.0;
        solution[i] = 0.0;
    }
    let mut p = ScalarBenchmark::new(
        "Negative Lovász theta of the five-cycle".into(),
        start,
        |x| DIAGONAL.iter().map(|&i| x[i]).sum::<f64>() - 2.0 * x.sum(),
    )?;
    p.linear_constraints = equalities(equations, array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    p.inequality = |x| {
        let mut matrix = SMatrix::<f64, 5, 5>::zeros();
        let mut k = 0;
        for i in 0..5 {
            for j in i..5 {
                matrix[(i, j)] = x[k];
                matrix[(j, i)] = x[k];
                k += 1;
            }
        }
        vec![-matrix.symmetric_eigenvalues().min()]
    };
    Ok(p.solution(solution, -5.0_f64.sqrt(), &["g1"]))
}
