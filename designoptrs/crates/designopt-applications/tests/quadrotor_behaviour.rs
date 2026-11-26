//! Protect source-model units, conditional hover semantics, caller boundaries, and fleet scaling.
//! Catalogue boxes here are analytic test fixtures. They contain no retail or bundled catalogue data.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_applications::{
    CatalogueHull, CatalogueTolerance, FleetConfig, QuadrotorCatalogues, QuadrotorComponent,
    QuadrotorConfig, QuadrotorModel, QuadrotorOptions, battery_cost, drone_individual_design_model,
    drone_individual_design_model_with_options, esc_cost, frame_cost, motor_cost, propeller_cost,
    quadrotor_uav_model, quadrotor_uav_model_with_options, reference_quadrotor_design,
};
use designopt_core::DesignOptError;
use designopt_regions::GeometryWorkPolicy;
use ndarray::{Array2, Axis, Slice, array};

/// Compare a finite response to a known source-formula fixture with a relative tolerance of `2e-12`.
fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 2e-12 * expected.abs().max(1.0),
        "actual={actual}, expected={expected}"
    );
}

/// Build one analytic axis-aligned test boundary. It does not represent a component catalogue.
fn analytic_boundary(dimension: usize, lower: f64, upper: f64) -> CatalogueHull {
    let mut points = Array2::zeros((2 * dimension, dimension));
    let mut normals = Array2::zeros(points.dim());
    for axis in 0..dimension {
        points[[2 * axis, axis]] = lower;
        points[[2 * axis + 1, axis]] = upper;
        normals[[2 * axis, axis]] = 1.0;
        normals[[2 * axis + 1, axis]] = -1.0;
    }
    CatalogueHull::from_facets(points, normals).unwrap()
}

/// Supply five explicitly artificial test boundaries with the source component widths `3,2,2,3,3`.
fn analytic_boundaries(lower: f64, upper: f64) -> QuadrotorCatalogues {
    QuadrotorCatalogues::new(
        analytic_boundary(3, lower, upper),
        analytic_boundary(2, lower, upper),
        analytic_boundary(2, lower, upper),
        analytic_boundary(3, lower, upper),
        analytic_boundary(3, lower, upper),
    )
    .unwrap()
}

/// Verify SI conversion and all five physical responses against independently calculated source-formula constants.
#[test]
fn source_reference_physics_retains_units_and_known_values() {
    let catalogues = analytic_boundaries(1.0, 3.0);
    let config = QuadrotorConfig::new(200.0).unwrap();
    let result = quadrotor_uav_model_with_options(
        reference_quadrotor_design().view(),
        &config,
        &catalogues,
        &QuadrotorOptions {
            keep_diagnostics: true,
            ..Default::default()
        },
    )
    .unwrap();
    let expected = [
        5.176160652272184,
        68.9767513159626,
        49.17979463444077,
        0.0,
        12.071067811865476,
    ];
    for (actual, expected) in result.performance().row(0).iter().copied().zip(expected) {
        close(actual, expected);
    }
    assert!(result.can_hover()[0]);
    // The artificial test boundary does not contain these catalogue-scale reference component values.
    assert!(
        result
            .physical_feasibility()
            .row(0)
            .iter()
            .all(|score| *score > 0.0)
    );
    let evidence = result.diagnostics().unwrap();
    assert_eq!(evidence.design_count, 1);
    close(evidence.samples[0].total_mass_kg, 0.729);
    close(evidence.samples[0].limiting_current_a, 48.0);
    close(evidence.samples[0].maximum_thrust_n, 37.017261143118);
    close(
        evidence.samples[0].conditional_ideal_hover_power_w,
        54.27915824637516,
    );
}

/// Verify doubled supported mass halves thrust/weight and scales ideal hover time by `2^-1.5`.
#[test]
fn payload_and_capacity_follow_momentum_theory() {
    let catalogues = analytic_boundaries(1.0, 10_000.0);
    let mut design = reference_quadrotor_design();
    let baseline = quadrotor_uav_model(
        design.view(),
        &QuadrotorConfig::new(200.0).unwrap(),
        &catalogues,
    )
    .unwrap();
    let heavy = quadrotor_uav_model(
        design.view(),
        &QuadrotorConfig::new(929.0).unwrap(),
        &catalogues,
    )
    .unwrap();
    close(
        heavy.performance()[[0, 0]] / baseline.performance()[[0, 0]],
        0.5,
    );
    close(
        heavy.performance()[[0, 1]] / baseline.performance()[[0, 1]],
        0.3535533905932738,
    );
    assert!(heavy.performance()[[0, 2]] < baseline.performance()[[0, 2]]);
    assert_eq!(
        heavy.physical_feasibility(),
        baseline.physical_feasibility()
    );
    design[[0, 7]] *= 2.0;
    let doubled = quadrotor_uav_model(
        design.view(),
        &QuadrotorConfig::new(200.0).unwrap(),
        &catalogues,
    )
    .unwrap();
    close(
        doubled.performance()[[0, 1]] / baseline.performance()[[0, 1]],
        2.0,
    );
    for column in [0, 2, 3, 4] {
        close(
            doubled.performance()[[0, column]],
            baseline.performance()[[0, column]],
        );
    }
    assert!(baseline.diagnostics().is_none());
}

/// Preserve positive conditional energy duration below hover capability, with exactly zero horizontal speed.
#[test]
fn insufficient_thrust_keeps_conditional_duration_and_zero_speed() {
    let catalogues = analytic_boundaries(1.0, 5.0);
    let mut designs = Array2::from_elem((2, 13), 2.0);
    designs[[1, 7]] = 4.0;
    let result = quadrotor_uav_model(
        designs.view(),
        &QuadrotorConfig::new(1e6).unwrap(),
        &catalogues,
    )
    .unwrap();
    assert!(result.can_hover().iter().all(|value| !*value));
    for sample in 0..2 {
        assert!(result.performance()[[sample, 0]] < 1.0);
        assert!(result.performance()[[sample, 1]] > 0.0);
        assert_eq!(result.performance()[[sample, 2]], 0.0);
    }
    close(
        result.performance()[[1, 1]] / result.performance()[[0, 1]],
        2.0,
    );
}

/// Check signed scores from all five caller boundaries, exact plane locations, normal scaling, and local roundoff.
#[test]
fn supplied_facets_control_all_component_scores_and_boundary_tolerance() {
    let catalogues = analytic_boundaries(1.0, 3.0);
    let designs = Array2::from_shape_fn((2, 13), |(sample, _)| if sample == 0 { 2.0 } else { 4.0 });
    let result = quadrotor_uav_model(
        designs.view(),
        &QuadrotorConfig::new(0.0).unwrap(),
        &catalogues,
    )
    .unwrap();
    for component in 0..5 {
        close(result.physical_feasibility()[[0, component]], -1.0);
        close(result.physical_feasibility()[[1, component]], 1.0);
    }
    let boundary = CatalogueHull::from_facets(
        array![[1.0, 0.0], [3.0, 0.0], [0.0, 1.0], [0.0, 3.0]],
        array![[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]],
    )
    .unwrap();
    let classified = boundary
        .classify(
            array![[2.0, 2.0], [3.0, 2.0], [4.0, 2.0]].view(),
            CatalogueTolerance::Absolute(0.0),
        )
        .unwrap();
    assert_eq!(classified.score, array![-2.0, 0.0, 2.0]);
    assert_eq!(classified.is_inside, array![true, true, false]);
    let just_outside = array![[3.0_f64.next_up(), 2.0]];
    assert!(
        !boundary
            .classify(just_outside.view(), CatalogueTolerance::Absolute(0.0))
            .unwrap()
            .is_inside[0]
    );
    assert!(
        boundary
            .classify(just_outside.view(), CatalogueTolerance::LocalRoundoff)
            .unwrap()
            .is_inside[0]
    );
}

/// Verify the optional native point constructor forms the triangle, rather than substituting its bounding box.
#[test]
fn native_point_hulls_preserve_convex_geometry_and_reject_degeneracy() {
    let hull = CatalogueHull::from_points(
        array![[1.0, 1.0], [3.0, 1.0], [1.0, 3.0]].view(),
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let result = hull
        .classify(
            array![[1.5, 1.5], [2.5, 2.5]].view(),
            CatalogueTolerance::LocalRoundoff,
        )
        .unwrap();
    assert_eq!(result.is_inside, array![true, false]);
    assert!(
        CatalogueHull::from_points(
            array![[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]].view(),
            &GeometryWorkPolicy::default()
        )
        .is_err()
    );
}

/// Compare every empirical single-component cost to source-formula constants and retain unused input validation.
///
/// The 5-inch frame costs `2.7722 * 25 + 18.855 = 88.16` (hand computation; Rust gives `88.16000000000001`), within
/// the relative tolerance `2e-12` of `close`.
/// Regression: a changed cost constant, such as the frame constant 18.553 with two exchanged digits.
#[test]
fn empirical_costs_match_source_constants_and_ignore_unused_columns() {
    let designs = reference_quadrotor_design();
    let expected = [
        26.4725529883469,
        88.16,
        157.433001599407,
        82.8971,
        2.6753699993838262,
    ];
    let fits = [
        motor_cost,
        frame_cost,
        esc_cost,
        battery_cost,
        propeller_cost,
    ];
    for (component, expected) in QuadrotorComponent::all().into_iter().zip(expected) {
        let first = component.first_column();
        let mut values = designs
            .slice_axis(Axis(1), Slice::from(first..first + component.dimension()))
            .to_owned();
        let fit = fits[component.output_column()];
        close(fit(values.view()).unwrap()[0], expected);
        values[[0, component.dimension() - 1]] *= 10.0;
        close(fit(values.view()).unwrap()[0], expected);
        values[[0, component.dimension() - 1]] = 0.0;
        assert!(matches!(
            fit(values.view()),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
}

/// Verify four motors/propellers per aircraft and quantity economies without changing system responses or scores.
#[test]
fn fleet_scaling_retains_quantities_and_independent_physical_responses() {
    let designs = reference_quadrotor_design();
    let catalogues = analytic_boundaries(1.0, 10_000.0);
    let system = quadrotor_uav_model(
        designs.view(),
        &QuadrotorConfig::new(200.0).unwrap(),
        &catalogues,
    )
    .unwrap();
    let fleet = drone_individual_design_model_with_options(
        designs.view(),
        &FleetConfig::new(200.0, 2, 0.0).unwrap(),
        &catalogues,
        &QuadrotorOptions {
            keep_diagnostics: true,
            ..Default::default()
        },
    )
    .unwrap();
    let single_costs = [
        26.4725529883469,
        88.16,
        157.433001599407,
        82.8971,
        2.6753699993838262,
    ];
    for (component, quantity) in [8.0, 2.0, 2.0, 2.0, 8.0].into_iter().enumerate() {
        close(
            fleet.performance()[[0, component]],
            single_costs[component] * quantity,
        );
    }
    for column in 0..5 {
        close(
            fleet.performance()[[0, column + 5]],
            system.performance()[[0, column]],
        );
    }
    assert_eq!(fleet.physical_feasibility(), system.physical_feasibility());
    assert_eq!(fleet.can_hover(), system.can_hover());
    assert_eq!(
        fleet.diagnostics().unwrap().component_quantities,
        [8.0, 2.0, 2.0, 2.0, 8.0]
    );
    let single = drone_individual_design_model(
        designs.view(),
        &FleetConfig::new(200.0, 1, -0.2).unwrap(),
        &catalogues,
    )
    .unwrap();
    let doubled = drone_individual_design_model(
        designs.view(),
        &FleetConfig::new(200.0, 2, -0.2).unwrap(),
        &catalogues,
    )
    .unwrap();
    for component in 0..5 {
        close(
            doubled.performance()[[0, component]] / single.performance()[[0, component]],
            1.7411011265922482,
        );
    }
}

/// Reject malformed and out-of-range inputs while retaining coherent empty-batch shapes.
#[test]
fn checked_inputs_and_numeric_failures_never_become_fake_feasibility() {
    assert!(QuadrotorConfig::new(-1.0).is_err());
    assert!(QuadrotorConfig::new(f64::NAN).is_err());
    assert!(FleetConfig::new(0.0, 0, 0.0).is_err());
    assert!(FleetConfig::new(0.0, 1, f64::NAN).is_err());
    assert!(FleetConfig::new(0.0, 100, -1e300).is_err());
    let catalogues = analytic_boundaries(1.0, 3.0);
    let config = QuadrotorConfig::new(0.0).unwrap();
    assert!(
        quadrotor_uav_model(Array2::from_elem((1, 12), 2.0).view(), &config, &catalogues).is_err()
    );
    assert!(
        quadrotor_uav_model(
            Array2::from_elem((1, 13), f64::NAN).view(),
            &config,
            &catalogues
        )
        .is_err()
    );
    assert!(matches!(
        esc_cost(array![[1e6, 1.0]].view()),
        Err(DesignOptError::Numerical(_))
    ));
    let mut tiny = reference_quadrotor_design();
    tiny[[0, 10]] = 1e-300;
    assert!(matches!(
        quadrotor_uav_model(tiny.view(), &config, &catalogues),
        Err(DesignOptError::Numerical(_))
    ));
    assert!(CatalogueHull::from_facets(array![[1.0, 1.0]], array![[0.0, 0.0]]).is_err());
    let empty = quadrotor_uav_model(Array2::zeros((0, 13)).view(), &config, &catalogues).unwrap();
    assert_eq!(empty.performance().dim(), (0, 5));
    assert_eq!(empty.physical_feasibility().dim(), (0, 5));
    assert!(empty.can_hover().is_empty());
}

/// Write one facet file in the catalogue CSV format: the exact header, then one row per facet.
/// Values use Rust's shortest round-trip text, which a reader turns back into the same binary64 value.
#[cfg(feature = "catalogue-io")]
fn write_facet_file(folder: &std::path::Path, component: QuadrotorComponent, hull: &CatalogueHull) {
    let mut text = designopt_applications::catalogue_csv_header(component).join(",");
    text.push('\n');
    for (point, normal) in hull
        .facet_points()
        .rows()
        .into_iter()
        .zip(hull.inward_normals().rows())
    {
        let fields: Vec<String> = point
            .iter()
            .chain(normal.iter())
            .map(|value| format!("{value:?}"))
            .collect();
        text.push_str(&fields.join(","));
        text.push('\n');
    }
    std::fs::write(folder.join(component.catalogue_filename()), text).unwrap();
}

/// Protects the catalogue file format: a folder of five facet files loads with exact values and per-file counts.
/// The regression is a lost or rounded value, a swapped point/normal half, or a wrong file or column name.
#[cfg(feature = "catalogue-io")]
#[test]
fn catalogue_folder_loads_exact_facets_from_the_five_files() {
    use designopt_applications::load_quadrotor_catalogues;
    use designopt_io::csv::CsvOptions;
    let folder = tempfile::tempdir().unwrap();
    for component in QuadrotorComponent::all() {
        write_facet_file(
            folder.path(),
            component,
            &analytic_boundary(component.dimension(), 1.0, 3.0),
        );
    }
    // Shortest round-trip decimals that need exact parsing, as a Python writer produces them.
    let motor = "point_kv,point_peak_current_a,point_mass_g,normal_kv,normal_peak_current_a,normal_mass_g\n\
                 7540.0,38.300000000000004,240.83333333333334,-0.0018868672857012198,0.9768158477872296,1e-05\n";
    std::fs::write(folder.path().join("motor_facets.csv"), motor).unwrap();
    let loaded = load_quadrotor_catalogues(folder.path(), &CsvOptions::default()).unwrap();
    let motor = loaded.catalogues.hull(QuadrotorComponent::Motor);
    assert_eq!(
        motor.facet_points(),
        &array![[7540.0, 38.300000000000004, 240.83333333333334]]
    );
    assert_eq!(
        motor.inward_normals(),
        &array![[-0.0018868672857012198, 0.9768158477872296, 1e-05]]
    );
    let frame = analytic_boundary(2, 1.0, 3.0);
    assert_eq!(
        loaded
            .catalogues
            .hull(QuadrotorComponent::Frame)
            .facet_points(),
        frame.facet_points()
    );
    assert_eq!(
        loaded
            .catalogues
            .hull(QuadrotorComponent::Frame)
            .inward_normals(),
        frame.inward_normals()
    );
    let facets: Vec<usize> = loaded.files.iter().map(|file| file.facets).collect();
    assert_eq!(facets, [1, 4, 4, 6, 6]);
    assert_eq!(
        loaded.files[0].input_bytes,
        std::fs::metadata(folder.path().join("motor_facets.csv"))
            .unwrap()
            .len() as usize
    );
}

/// Protects the format checks: a wrong header, a bad value, a zero normal, or a missing file fails with a typed error.
/// The regression is a file that loads with columns in the wrong place or with a silent default value.
#[cfg(feature = "catalogue-io")]
#[test]
fn catalogue_files_reject_wrong_headers_values_and_missing_files() {
    use designopt_applications::{catalogue_hull_from_csv_records, load_quadrotor_catalogues};
    use designopt_io::csv::CsvOptions;
    let records = |rows: &[&str]| -> Vec<Vec<String>> {
        rows.iter()
            .map(|row| row.split(',').map(str::to_owned).collect())
            .collect()
    };
    let header = "point_size_in,point_mass_g,normal_size_in,normal_mass_g";
    let good = records(&[header, "3.0,38.5,-1.0,0.0"]);
    assert!(catalogue_hull_from_csv_records(QuadrotorComponent::Frame, &good).is_ok());
    assert!(catalogue_hull_from_csv_records(QuadrotorComponent::Esc, &good).is_err());
    for bad in [
        records(&[
            "point_mass_g,point_size_in,normal_size_in,normal_mass_g",
            "3.0,38.5,-1.0,0.0",
        ]),
        records(&[
            "Point_size_in,point_mass_g,normal_size_in,normal_mass_g",
            "3.0,38.5,-1.0,0.0",
        ]),
        records(&[header]),
        records(&[header, "3.0,,-1.0,0.0"]),
        records(&[header, "3.0,NaN,-1.0,0.0"]),
        records(&[header, "3.0,inf,-1.0,0.0"]),
        records(&[header, "3.0, 38.5,-1.0,0.0"]),
        records(&[header, "3.0,38.5,0.0,0.0"]),
        records(&[header, "3.0,38.5,-1.0"]),
    ] {
        assert!(matches!(
            catalogue_hull_from_csv_records(QuadrotorComponent::Frame, &bad),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    let folder = tempfile::tempdir().unwrap();
    assert!(matches!(
        load_quadrotor_catalogues(folder.path(), &CsvOptions::default()),
        Err(DesignOptError::Io(_))
    ));
}

/// Voltage caps low-Kv thrust and scales battery energy, while diagnostics explain the active speed bound.
#[test]
fn voltage_limits_speed_and_fleet_forwarding_preserves_physical_responses() {
    let catalogues = analytic_boundaries(1.0, 30_000.0);
    let mut design = reference_quadrotor_design();
    design[[0, 0]] = 1000.0;
    let full_config = QuadrotorConfig::new(200.0).unwrap();
    let half_config = full_config.with_battery_voltage(12.0).unwrap();
    let full = quadrotor_uav_model(design.view(), &full_config, &catalogues).unwrap();
    let half = quadrotor_uav_model(design.view(), &half_config, &catalogues).unwrap();
    assert_eq!(full_config.battery_voltage(), 24.0);
    for (result, speed) in [(&full, 400.0), (&half, 200.0)] {
        assert!(result.speed_diagnostics().voltage_bound_active[0]);
        close(result.speed_diagnostics().no_load_speed_bound[0], speed);
        close(
            result.speed_diagnostics().accepted_rotational_speed[0],
            speed,
        );
    }
    close(
        half.performance()[[0, 0]] / full.performance()[[0, 0]],
        0.25,
    );
    close(half.performance()[[0, 1]] / full.performance()[[0, 1]], 0.5);
    let fleet = drone_individual_design_model(
        design.view(),
        &FleetConfig::new(200.0, 2, -0.2)
            .unwrap()
            .with_battery_voltage(12.0)
            .unwrap(),
        &catalogues,
    )
    .unwrap();
    for column in 0..5 {
        close(
            fleet.performance()[[0, column + 5]],
            half.performance()[[0, column]],
        );
    }
    close(
        fleet.speed_diagnostics().accepted_rotational_speed[0],
        200.0,
    );
    let reference = reference_quadrotor_design();
    let normal = quadrotor_uav_model(reference.view(), &full_config, &catalogues).unwrap();
    let doubled = quadrotor_uav_model(
        reference.view(),
        &full_config.with_battery_voltage(48.0).unwrap(),
        &catalogues,
    )
    .unwrap();
    assert!(!normal.speed_diagnostics().voltage_bound_active[0]);
    close(
        doubled.performance()[[0, 1]] / normal.performance()[[0, 1]],
        2.0,
    );
    for column in [0, 2, 3, 4] {
        close(
            doubled.performance()[[0, column]],
            normal.performance()[[0, column]],
        );
    }
    for voltage in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            QuadrotorConfig::new(0.0)
                .unwrap()
                .with_battery_voltage(voltage)
                .is_err()
        );
    }
}

/// The score-reusing model returns the plain model results for repeated, changed, and remembered blocks.
/// This regression protects the reuse contract: reuse changes work only, never scores or responses.
#[test]
fn score_reusing_model_equals_the_plain_model_for_repeated_blocks() {
    let catalogues = analytic_boundaries(2.0, 6000.0);
    let config = QuadrotorConfig::new(150.0).unwrap();
    let reference = reference_quadrotor_design();
    // Rows 0-1 repeat every block. Row 2 changes the propeller. Row 3 changes the motor and leaves the
    // catalogue box in one coordinate, so its motor score is positive.
    let mut designs = Array2::from_shape_fn((4, 13), |(_, column)| reference[[0, column]]);
    designs[[2, 10]] = 6.0;
    designs[[3, 0]] = 9000.0;
    let mut model = QuadrotorModel::new(config, &catalogues, QuadrotorOptions::default());
    let bits = |values: &Array2<f64>| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    // The second call starts with the remembered last block; the third reverses the row order.
    let reversed = designs
        .slice_axis(Axis(0), Slice::new(0, None, -1))
        .to_owned();
    for batch in [designs.clone(), designs.clone(), reversed] {
        let plain = quadrotor_uav_model(batch.view(), &config, &catalogues).unwrap();
        let reused = model.evaluate(batch.view()).unwrap();
        assert_eq!(bits(reused.performance()), bits(plain.performance()));
        assert_eq!(
            bits(reused.physical_feasibility()),
            bits(plain.physical_feasibility())
        );
        assert_eq!(reused.can_hover(), plain.can_hover());
    }
    assert!(
        model
            .evaluate(designs.view())
            .unwrap()
            .physical_feasibility()[[3, 0]]
            > 0.0
    );
    let fleet = FleetConfig::new(150.0, 3, -0.1).unwrap();
    let plain = drone_individual_design_model(designs.view(), &fleet, &catalogues).unwrap();
    let reused = model.evaluate_fleet(designs.view(), &fleet).unwrap();
    assert_eq!(bits(reused.performance()), bits(plain.performance()));
    let other_payload = FleetConfig::new(151.0, 3, -0.1).unwrap();
    assert!(matches!(
        model.evaluate_fleet(designs.view(), &other_payload),
        Err(DesignOptError::InvalidInput(_))
    ));
}
