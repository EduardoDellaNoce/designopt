//! Check conic program dimensions and symmetric slack coordinates.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::SQRT_2;

use designopt_core::Result;
use designopt_point::conic_program::{
    Cone, ConicProgram, NonnegativeCone, PositiveSemidefiniteCone, SecondOrderCone,
};
use ndarray::{Array1, Array2, array};

/// Keep equality rows separate from a fixed sequence of slack blocks.
#[test]
fn mixed_cone_blocks_keep_their_order_and_coefficients() -> Result<()> {
    let cones = vec![
        Cone::SecondOrder(SecondOrderCone::new(3)?),
        NonnegativeCone::new(1)?.into(),
        PositiveSemidefiniteCone::new(2)?.into(),
    ];
    let model = ConicProgram::new(
        array![1.],
        array![[1.]],
        array![1.],
        Array2::from_shape_fn((7, 1), |(i, _)| i as f64),
        Array1::ones(7),
        cones.clone(),
    )?;
    assert_eq!(model.cones(), cones.as_slice());
    assert_eq!(&model.a().dot(&array![1.]), model.b());
    assert_eq!(
        model.h() - model.g().dot(&array![1.]),
        array![1., 0., -1., -2., -3., -4., -5.]
    );
    Ok(())
}

/// Count both copies of each off-diagonal entry in the matrix inner product.
#[test]
fn symmetric_packing_preserves_trace_products() -> Result<()> {
    let cone = PositiveSemidefiniteCone::new(3)?;
    let first = array![[1., 2., 3.], [2., 4., 5.], [3., 5., 6.]];
    let second = Array2::ones((3, 3));
    let packed = cone.pack(first.view())?;
    assert_eq!(
        packed,
        array![1., 2. * SQRT_2, 3. * SQRT_2, 4., 5. * SQRT_2, 6.]
    );
    let unpacked = cone.unpack(packed.view())?;
    assert!((&unpacked - &first).iter().all(|x| x.abs() < 1e-15));
    let product = packed.dot(&cone.pack(second.view())?);
    let trace = first.dot(&second).diag().sum();
    assert!((product - trace).abs() <= 4. * f64::EPSILON * trace);
    Ok(())
}

/// Reject unequal triangles, overflow during scaling and invalid packed entries.
#[test]
fn symmetric_packing_rejects_lost_coefficients() -> Result<()> {
    let cone = PositiveSemidefiniteCone::new(2)?;
    assert!(cone.pack(array![[0., 1.], [2., 0.]].view()).is_err());
    assert!(
        cone.pack(Array2::from_elem((2, 2), f64::MAX).view())
            .is_err()
    );
    assert!(cone.unpack(array![1., 2.].view()).is_err());
    assert!(cone.unpack(array![1., f64::NAN, 1.].view()).is_err());
    Ok(())
}

/// Prevent invalid blocks or a wrapped dimension sum from matching the slack length.
#[test]
fn cone_sizes_must_cover_the_slack_exactly() -> Result<()> {
    assert!(NonnegativeCone::new(0).is_err());
    assert!(SecondOrderCone::new(1).is_err());
    assert!(PositiveSemidefiniteCone::new(0).is_err());
    assert!(PositiveSemidefiniteCone::new(usize::MAX).is_err());
    let build = |cones| {
        ConicProgram::new(
            array![1.],
            Array2::zeros((0, 1)),
            Array1::zeros(0),
            array![[1.]],
            array![1.],
            cones,
        )
    };
    assert!(build(vec![PositiveSemidefiniteCone::new(2)?.into()]).is_err());
    assert!(
        build(vec![
            NonnegativeCone::new(usize::MAX)?.into(),
            SecondOrderCone::new(2)?.into()
        ])
        .is_err()
    );
    Ok(())
}

/// Require a nonempty objective and finite coefficients with matching dimensions.
#[test]
fn equality_only_programs_still_check_all_coefficient_shapes() -> Result<()> {
    let build = |c, a, b, g| ConicProgram::new(c, a, b, g, Array1::zeros(0), vec![]);
    let no_rows = Array2::zeros((0, 1));
    build(array![1.], array![[1.]], array![2.], no_rows.clone())?;
    assert!(
        build(
            Array1::zeros(0),
            Array2::zeros((0, 0)),
            Array1::zeros(0),
            Array2::zeros((0, 0))
        )
        .is_err()
    );
    assert!(
        build(
            array![1.],
            array![[1.]],
            array![f64::INFINITY],
            no_rows.clone()
        )
        .is_err()
    );
    assert!(build(array![1.], array![[1.]], array![1., 2.], no_rows).is_err());
    assert!(build(array![1.], array![[1.]], array![1.], Array2::zeros((0, 2))).is_err());
    Ok(())
}
