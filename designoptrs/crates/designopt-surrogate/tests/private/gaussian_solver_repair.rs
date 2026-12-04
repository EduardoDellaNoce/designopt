//! Stop decisions of the native Gaussian-process covariance solver. Included only by the owning private module.

use super::*;

struct AnalyticFixture {
    value: fn(ArrayView1<'_, f64>) -> f64,
    derivative: fn(ArrayView1<'_, f64>) -> Array1<f64>,
}

impl GaussianLogLikelihood for AnalyticFixture {
    /// Evaluate a finite scalar numerical fixture in unconstrained coordinates.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        Ok((self.value)(point))
    }
    /// Return the fixture's analytic derivative in the same coordinate order.
    fn gradient(&mut self, point: ArrayView1<'_, f64>) -> Result<Option<Array1<f64>>> {
        Ok(Some((self.derivative)(point)))
    }
}

/// Drive the actual native solver with a literal smooth objective and its analytic derivative.
fn solve_fixture(
    mut objective: AnalyticFixture,
    initial: Array1<f64>,
    iterations: usize,
) -> crate::GaussianCovarianceSolution {
    let coordinates: Vec<_> = (0..initial.len())
        .map(|coordinate| GaussianLogParameter::LengthScale { coordinate })
        .collect();
    let mut problem = GaussianCovarianceProblem {
        objective: &mut objective,
        initial: initial.view(),
        coordinates: &coordinates,
        noise_standard_deviation_lower_bound: 1e-3,
        analytic_gradient: true,
        start_index: 0,
        start_count: 1,
        maximum_iterations: iterations,
        step_tolerance: 1e-6,
    };
    native_bfgs(&mut problem).unwrap()
}

/// Rounded equality in the likelihood is no progress, even when the analytic gradient remains nonzero.
#[test]
fn rounded_likelihood_equality_reports_line_search_stop() {
    let fixture = AnalyticFixture {
        value: |x| 1e20 + 1e-5 * x[0],
        derivative: |_| Array1::from_vec(vec![1e-5]),
    };
    let initial = Array1::from_vec(vec![100.0]);
    let solution = solve_fixture(fixture, initial.clone(), 1);
    assert_eq!(solution.status, GaussianOptimizerStatus::LineSearchStopped);
    assert_eq!(solution.log_parameters, Some(initial));
}

/// A stiff direction forces a tiny backtracked displacement while a large derivative remains.
#[test]
fn backtracking_does_not_convert_a_large_full_step_into_convergence() {
    let fixture = AnalyticFixture {
        value: |x| 0.5 * (1e16 * x[0] * x[0] + x[1] * x[1]),
        derivative: |x| Array1::from_vec(vec![1e16 * x[0], x[1]]),
    };
    let solution = solve_fixture(fixture, Array1::from_vec(vec![1e-8, 1.0]), 1);
    assert_eq!(solution.status, GaussianOptimizerStatus::Nonconverged);
}

/// A full Newton-equivalent first step reaches the exact minimum at the last permitted iteration.
#[test]
fn final_accepted_iterate_is_checked_for_gradient_convergence() {
    let fixture = AnalyticFixture {
        value: |x| 0.5 * x[0] * x[0],
        derivative: |x| Array1::from_vec(vec![x[0]]),
    };
    let solution = solve_fixture(fixture, Array1::from_vec(vec![2.0]), 1);
    assert_eq!(solution.status, GaussianOptimizerStatus::Converged);
    assert_eq!(solution.log_parameters, Some(Array1::from_vec(vec![0.0])));
}
