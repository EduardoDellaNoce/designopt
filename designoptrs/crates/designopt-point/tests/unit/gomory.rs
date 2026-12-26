//! Exact endpoint checks on mixed-integer Gomory cuts.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{LinearProgram, ProgramBounds, SimplexBasis, exact, gomory_cut};
use designopt_core::Result;
use ndarray::array;
use num_rational::BigRational;

/// Rounding one third to the nearest float can remove a tight endpoint.
#[test]
fn both_ends_of_each_integer_slice_survive_directed_rounding() -> Result<()> {
    for sign in [1.0, -1.0] {
        let bounds = if sign > 0.0 {
            ProgramBounds::new(
                array![-4., -1., -1.5],
                array![4., f64::INFINITY, f64::INFINITY],
            )?
        } else {
            ProgramBounds::new(
                array![-4., f64::NEG_INFINITY, f64::NEG_INFINITY],
                array![4., 1., 1.5],
            )?
        };
        let mut model = LinearProgram::new(array![-sign, 0., 0.], bounds)?;
        model.constraints.equality_matrix = array![[3., 1., 3.]];
        model.constraints.equality_rhs = array![0.];
        let basis = SimplexBasis {
            columns: vec![0],
            at_upper: vec![false, sign < 0., sign < 0.],
            inequality_count: 0,
        };
        let point = array![11. / 6., -1., -1.5] * sign;
        let (row, rhs) = gomory_cut(&model, &basis, &point, &[0]).expect("a separating cut");
        assert!(row.dot(&point) > rhs);

        // At fixed x the line 3x + y + 3z = 0 ends at y = -1 and z = -3/2.
        // Reflecting all three coordinates tests upper bounds without finite lower bounds.
        let [a, b, c] = [0, 1, 2].map(|j| exact(sign * row[j]));
        let third = BigRational::new(1.into(), 3.into());
        for x in -4..=1 {
            let x = exact(f64::from(x));
            assert!(&a * &x - &b + &c * (&third - &x) <= exact(rhs));
            assert!(&a * &x + &b * (exact(4.5) - exact(3.) * &x) - &c * exact(1.5) <= exact(rhs));
        }
    }
    Ok(())
}

/// Substituting a split variable's origin as a lower bound could exclude (2, -1).
#[test]
fn split_origin_is_not_a_lower_bound() -> Result<()> {
    let bounds = ProgramBounds::new(array![0., f64::NEG_INFINITY], array![3., 2.])?;
    let mut model = LinearProgram::new(array![0., 0.], bounds)?;
    model.constraints.equality_matrix = array![[2., 1.]];
    model.constraints.equality_rhs = array![3.];
    let basis = SimplexBasis {
        columns: vec![0],
        at_upper: vec![false, false],
        inequality_count: 0,
    };
    assert!(gomory_cut(&model, &basis, &array![1.5, 0.], &[0]).is_none());
    Ok(())
}
