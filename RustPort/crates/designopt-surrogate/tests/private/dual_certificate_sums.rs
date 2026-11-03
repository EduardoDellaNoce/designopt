//! Behavior test of the correctly rounded equality-residual sum. Included only by the owning private module.

use super::*;

/// Protects against an equality residual that is not rounded once. The partials of `[1, 2^-53, 2^-106]` are the
/// terms themselves. Their ordinary sum rounds `2^-106 + 2^-53` to `2^-53`, and then `1 + 2^-53` to 1 at a tie.
/// The exact sum lies past that tie, so the correctly rounded sum is `1 + 2^-52`, as Python `math.fsum` gives.
#[test]
fn exact_sum_rounds_a_tie_that_smaller_partials_break() {
    let (sum, bound) = exact_sum([1.0, 2.0_f64.powi(-53), 2.0_f64.powi(-106)]);
    assert_eq!(sum, 1.0 + f64::EPSILON);
    assert_eq!(bound, UNIT_ROUNDOFF * sum);
}
