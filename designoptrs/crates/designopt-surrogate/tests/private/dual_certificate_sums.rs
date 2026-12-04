//! The correctly rounded equality-residual sum. Included only by the owning private module.

use super::*;

/// The equality-residual sum is rounded once, so a tie that smaller partials break rounds as Python `math.fsum` does.
#[test]
fn exact_sum_rounds_a_tie_that_smaller_partials_break() {
    // The partials are the terms themselves. An ordinary sum rounds `2^-106 + 2^-53` to `2^-53`, and then
    // `1 + 2^-53` to 1 at a tie. The exact sum lies past that tie, so the correct result is `1 + 2^-52`.
    let (sum, bound) = exact_sum([1.0, 2.0_f64.powi(-53), 2.0_f64.powi(-106)]);
    assert_eq!(sum, 1.0 + f64::EPSILON);
    assert_eq!(bound, UNIT_ROUNDOFF * sum);
}
