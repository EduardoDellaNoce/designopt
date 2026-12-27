//! Check interpolation, curvature updates and geometry for model-based search.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::InterpolationSet;
use ndarray::{Array1, Array2, Axis, Slice, array};
use serde_json::Value;

fn samples(count: usize) -> Array2<f64> {
    array![
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
        [1.0, 1.0]
    ]
    .slice_axis_move(Axis(0), Slice::from(..count))
}

fn vector(values: &Value) -> Array1<f64> {
    Array1::from_iter(
        values
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap()),
    )
}

fn matrix(values: &Value) -> Array2<f64> {
    let rows = values.as_array().unwrap();
    Array2::from_shape_fn((rows.len(), rows[0].as_array().unwrap().len()), |(i, j)| {
        rows[i][j].as_f64().unwrap()
    })
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "{actual} differs from {expected}"
    );
}

fn check_vector(actual: &Array1<f64>, expected: &Array1<f64>) {
    assert_eq!(actual.len(), expected.len());
    for (&x, &y) in actual.iter().zip(expected) {
        close(x, y);
    }
}

/// A mixed term counts twice in the squared Frobenius norm.
#[test]
fn models_match_designoptpy() {
    let data: Value = serde_json::from_str(include_str!(
        "../data/reference-vectors/G114-interpolation-models.json"
    ))
    .unwrap();
    let points = matrix(&data["points"]);
    let origin = vector(&data["origin"]);
    let models = InterpolationSet::new(&points, &points.row(0).to_owned())
        .unwrap()
        .shifted(&origin)
        .unwrap();
    assert_eq!(models.origin(), &origin);
    let values = vector(&data["values"]);
    let previous = matrix(&data["previous_hessian"]);
    let model = models.fit(&values, Some(&previous)).unwrap();
    close(model.constant, data["constant"].as_f64().unwrap());
    check_vector(&model.gradient, &vector(&data["gradient"]));
    // Eliminating the affine coefficients leaves dH_11 + 2 dH_12 = 6.
    // The shortest symmetric correction is parallel to [[1, 1], [1, 0]].
    let expected = matrix(&data["hessian"]);
    for ((i, j), &x) in model.hessian.indexed_iter() {
        close(x, expected[[i, j]]);
    }
    for (point, &value) in points.rows().into_iter().zip(&values) {
        close(model.value(&point.to_owned()).unwrap(), value);
    }
    let trial = vector(&data["trial"]);
    check_vector(
        &models.lagrange_values(&trial).unwrap(),
        &vector(&data["lagrange_values"]),
    );
    check_vector(
        &models.denominators(&trial).unwrap(),
        &vector(&data["denominators"]),
    );
    let radius = data["radius"].as_f64().unwrap();
    let index = data["index"].as_u64().unwrap() as usize;
    check_vector(
        &models.geometry_point(index, radius).unwrap(),
        &vector(&data["geometry_point"]),
    );
    close(
        models.poisedness(radius, None).unwrap(),
        data["poisedness"].as_f64().unwrap(),
    );
}

/// A constant level must not leak into different simplex gradients.
#[test]
fn simplex_fits_share_the_geometry() {
    let points = samples(3);
    let models = InterpolationSet::new(&points, &points.row(1).to_owned()).unwrap();
    for gradient in [array![2.0, -1.0], array![-0.5, 3.0]] {
        let model = models.fit(&(points.dot(&gradient) + 1e12), None).unwrap();
        check_vector(&model.gradient, &gradient);
        assert!(model.hessian.iter().all(|&x| x == 0.0));
        close(
            model.change(&array![2.0, 3.0]).unwrap(),
            2.0 * gradient[0] + 3.0 * gradient[1],
        );
    }
}

/// Repeated replacements must preserve mixed curvature in physical units.
#[test]
fn full_quadratic_survives_replacements_and_origin_shifts() {
    let origin = array![1e8, -1e8];
    let points = samples(6) / 4.0 + &origin;
    let mut models = InterpolationSet::new(&points, &origin).unwrap();
    let hessian = array![[3.0, -2.0], [-2.0, -4.0]];
    let gradient = array![1.0, 2.0];
    for i in 0..15 {
        let index = i % points.nrows();
        let point = &points.row(index) + array![((i + 1) % 4) as f64, (i % 5) as f64] / 64.0;
        models = models.replace(index, &point, Some(&point)).unwrap();
        let steps = models.points() - &origin;
        let values = Array1::from_iter(
            steps
                .rows()
                .into_iter()
                .map(|step| 2.0 + step.dot(&gradient) + 0.5 * step.dot(&hessian.dot(&step))),
        );
        let model = models.fit(&values, None).unwrap().shifted(&origin).unwrap();
        close(model.constant, 2.0);
        check_vector(&model.gradient, &gradient);
        for ((i, j), &x) in model.hessian.indexed_iter() {
            close(x, hessian[[i, j]]);
        }
    }
}

/// Both individual and simultaneous cardinal evaluations must reproduce unit data.
#[test]
fn lagrange_polynomials_interpolate_unit_data() {
    for count in 3..=6 {
        let points = samples(count);
        let models = InterpolationSet::new(&points, &points.row(2).to_owned()).unwrap();
        for (i, row) in points.rows().into_iter().enumerate() {
            let point = row.to_owned();
            let together = models.lagrange_values(&point).unwrap();
            for (j, &value) in together.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                close(value, expected);
                close(models.lagrange(j).unwrap().value(&point).unwrap(), expected);
            }
        }
    }
}

/// A geometry step should improve the largest magnitude for the crowded point.
#[test]
fn geometry_improves_a_crowded_sample() {
    for count in [3, 5, 6] {
        let mut points = samples(count);
        points[[1, 0]] = 0.01;
        let models = InterpolationSet::new(&points, &points.row(0).to_owned()).unwrap();
        let point = models.geometry_point(1, 1.0).unwrap();
        assert!(point[0].hypot(point[1]) <= 1.0);
        let before = models.poisedness(1.0, Some(1)).unwrap();
        assert!(before > 50.0);
        close(
            models.lagrange(1).unwrap().value(&point).unwrap().abs(),
            before,
        );
        let improved = models.replace(1, &point, None).unwrap();
        close(improved.poisedness(1.0, Some(1)).unwrap(), 1.0);
        assert!(improved.poisedness(1.0, None).unwrap() < models.poisedness(1.0, None).unwrap());
    }
}

/// Dependent conditions must not give an apparently usable interpolation set.
#[test]
fn dependent_samples_are_rejected() {
    let origin = array![0.0, 0.0];
    assert!(InterpolationSet::new(&array![[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]], &origin).is_none());
    for count in 4..=6 {
        let points = samples(count);
        let models = InterpolationSet::new(&points, &origin).unwrap();
        assert!(models.replace(1, &origin, None).is_none());
    }
}

/// A change of units must preserve the model or report unrepresentable derivatives.
#[test]
fn physical_derivatives_are_checked_after_rescaling() {
    for scale in [1e-100, 1e100] {
        let points = samples(5) * scale;
        let models = InterpolationSet::new(&points, &array![0.0, 0.0]).unwrap();
        let model = models.fit(&array![2.0, 4.0, -1.0, 1.0, 3.0], None).unwrap();
        check_vector(&(model.gradient * scale), &array![1.5, -2.0]);
        close(model.hessian[[0, 0]] * scale * scale, 1.0);
        close(model.hessian[[1, 1]] * scale * scale, -2.0);
        close(models.poisedness(scale, Some(1)).unwrap(), 1.0);
    }
    for scale in [1e-200, 1e200] {
        let models =
            InterpolationSet::new(&array![[-scale], [0.0], [scale]], &array![0.0]).unwrap();
        assert!(models.fit(&array![1.0, 0.0, 1.0], None).is_none());
    }
}

/// Subtracting larger curvature must not erase the observations.
#[test]
fn restoration_checks_the_original_observations() {
    let points = samples(4);
    let models = InterpolationSet::new(&points, &array![0.0, 0.0]).unwrap();
    let prior = array![[1e18, 0.0], [0.0, 0.0]];
    assert!(
        models
            .fit(&array![0.0, 1.0, 0.0, 1.0], Some(&prior))
            .is_none()
    );
}

/// A step below the coordinate spacing must not produce a misleading point.
#[test]
fn geometry_rejects_excessive_coordinate_rounding() {
    let models = InterpolationSet::new(&array![[1e8], [1e8 + 1.0]], &array![1e8]).unwrap();
    assert!(models.geometry_point(1, 1e-8).is_none());
}
