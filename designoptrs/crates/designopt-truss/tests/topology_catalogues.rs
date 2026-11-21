//! Protect the three truss topology catalogues: their data, their rigidity at the start, and their names.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "fixtures/reference_vectors.rs"]
mod reference_vectors;

use designopt_core::DesignBox;
use designopt_truss::{
    BarPropertyTrussStudyName, MovableNodeProperties, MovableNodeTrussStudyName,
    TrussApplicationDefinition, TrussError, TrussMappingResult, TrussTopologyName,
    bar_property_truss_study, evaluate_movable_node_truss,
    evaluate_truss_bar_properties_fixed_material, movable_node_truss_study, truss_topology,
    two_bar_definition,
};
use ndarray::{Array1, Array2, Axis};
use reference_vectors::{
    assert_matrix_close, assert_values_close, boolean_matrix, index_matrix, matrix, number,
    numbers, reference_vector,
};
use serde_json::Value;

/// Assert that a definition holds the geometry of a catalogue vector entry exactly.
///
/// The entry stores the positions at the start, the movable mask, the support mask, the forces, and
/// the connectivity. The expected base positions are the start positions with NaN where a coordinate
/// moves; the expected supports are zero where a coordinate is fixed and NaN where it is free.
fn assert_definition(definition: &TrussApplicationDefinition, entry: &Value, context: &str) {
    let movable = boolean_matrix(&entry["movable"]);
    let mut positions = matrix(&entry["node_positions_at_start"]);
    positions.zip_mut_with(&movable, |value, &moves| {
        if moves {
            *value = f64::NAN;
        }
    });
    let supports = boolean_matrix(&entry["fixed_coordinates"])
        .mapv(|fixed| if fixed { 0.0 } else { f64::NAN });
    for (actual, expected, part) in [
        (definition.node_positions(), &positions, "node_positions"),
        (definition.prescribed_displacements(), &supports, "supports"),
        (
            definition.node_forces(),
            &matrix(&entry["node_forces"]),
            "node_forces",
        ),
    ] {
        assert_matrix_close(
            actual.view(),
            expected.view(),
            0.0,
            0.0,
            &format!("{context} {part}"),
        );
    }
    assert_eq!(
        definition.connectivity(),
        &index_matrix(&entry["connectivity"]),
        "{context} connectivity"
    );
}

/// Assert that a design box equals a `{lower, upper}` vector record exactly.
fn assert_design_box(actual: &DesignBox, expected: &Value, context: &str) {
    assert_values_close(
        actual.lower().iter().copied(),
        &numbers(&expected["lower"]),
        0.0,
        0.0,
        &format!("{context} lower"),
    );
    assert_values_close(
        actual.upper().iter().copied(),
        &numbers(&expected["upper"]),
        0.0,
        0.0,
        &format!("{context} upper"),
    );
}

/// Assert that an optional camera position equals a vector value (three numbers or `null`).
fn assert_camera(actual: Option<[f64; 3]>, expected: &Value, context: &str) {
    match actual {
        None => assert!(expected.is_null(), "{context} camera_position"),
        Some(camera) => assert_values_close(camera, &numbers(expected), 0.0, 0.0, context),
    }
}

/// Read a nonnegative integer field of a vector entry.
fn count(entry: &Value, field: &str) -> usize {
    usize::try_from(entry[field].as_u64().expect("count")).expect("usize count")
}

/// The ten library topologies, the eight bar-property studies, and the seven movable-node studies
/// equal the DesignOptPy reference vectors, in catalogue order. Floats, integers, Booleans, and
/// texts compare exactly; NaN marks the movable coordinates and the free supports.
///
/// Regression: a mistyped node, bar, bound, load, or setting, an off-by-one in a chain generator,
/// a lost scale factor, or catalogue entries that drift from DesignOptPy.
#[test]
fn catalogues_match_the_reference_vectors() {
    let library = reference_vector("G283-truss-topologies.json");
    let entries = library["entries"].as_array().unwrap();
    assert_eq!(entries.len(), TrussTopologyName::ALL.len());
    for (entry, name) in entries.iter().zip(TrussTopologyName::ALL) {
        assert_eq!(entry["name"], name.name());
        let topology = truss_topology(name);
        let context = name.name();
        assert_eq!(topology.name, name);
        assert_definition(&topology.definition, entry, context);
        assert_values_close(
            topology.initial_design.iter().copied(),
            &numbers(&entry["initial_design"]),
            0.0,
            0.0,
            context,
        );
        match &topology.design_space {
            None => assert!(entry["design_space"].is_null(), "{context} design_space"),
            Some(design_space) => assert_design_box(design_space, &entry["design_space"], context),
        }
        assert_eq!(
            topology.figure_size_multiplier,
            number(&entry["figure_size_multiplier"])
        );
        assert_camera(topology.camera_position, &entry["camera_position"], context);
    }

    let bar_studies = reference_vector("G245-bar-property-truss-studies.json");
    let entries = bar_studies["entries"].as_array().unwrap();
    assert_eq!(entries.len(), BarPropertyTrussStudyName::ALL.len());
    for (entry, name) in entries.iter().zip(BarPropertyTrussStudyName::ALL) {
        assert_eq!(entry["name"], name.name());
        let study = bar_property_truss_study(name);
        let context = name.name();
        assert_eq!(study.name, name);
        assert_definition(&study.definition, entry, context);
        assert_eq!(
            study.maximum_iterations_per_phase,
            count(entry, "maximum_iterations_per_phase")
        );
        assert_eq!(study.growth_rate, number(&entry["growth_rate"]));
        assert_eq!(study.trimming_passes, entry["trimming_passes"]);
    }

    let movable_studies = reference_vector("G247-movable-node-truss-studies.json");
    let entries = movable_studies["entries"].as_array().unwrap();
    assert_eq!(entries.len(), MovableNodeTrussStudyName::ALL.len());
    for (entry, name) in entries.iter().zip(MovableNodeTrussStudyName::ALL) {
        assert_eq!(entry["name"], name.name());
        let study = movable_node_truss_study(name);
        let context = name.name();
        assert_eq!(study.name, name);
        assert_definition(&study.definition, entry, context);
        assert_eq!(
            [study.cross_section_area, study.young_modulus, study.density],
            [
                number(&entry["cross_section_area"]),
                number(&entry["young_modulus"]),
                number(&entry["density"]),
            ]
        );
        let units = &entry["units"];
        assert_eq!(
            [
                study.units.length,
                study.units.force,
                study.units.mass,
                study.units.stress,
                study.units.density,
                study.units.area,
                study.units.inertia,
            ],
            [
                "length", "force", "mass", "stress", "density", "area", "inertia"
            ]
            .map(|field| units[field].as_str().unwrap())
        );
        assert_values_close(
            study.initial_design.iter().copied(),
            &numbers(&entry["initial_design"]),
            0.0,
            0.0,
            context,
        );
        assert_design_box(
            &study.displacement_design_space,
            &entry["displacement_design_space"],
            context,
        );
        assert_design_box(
            &study.mass_design_space,
            &entry["mass_design_space"],
            context,
        );
        assert_eq!(
            [
                study.number_samples,
                study.displacement_maximum_iterations_per_phase,
                study.mass_maximum_iterations_per_phase,
                study.displacement_and_mass_maximum_iterations_per_phase,
                study.random_truss_count,
            ],
            [
                "number_samples",
                "displacement_maximum_iterations_per_phase",
                "mass_maximum_iterations_per_phase",
                "displacement_and_mass_maximum_iterations_per_phase",
                "random_truss_count",
            ]
            .map(|field| count(entry, field))
        );
        assert_eq!(
            [study.displacement_growth_rate, study.mass_growth_rate],
            [
                number(&entry["displacement_growth_rate"]),
                number(&entry["mass_growth_rate"]),
            ]
        );
        assert_eq!(study.trimming_passes, entry["trimming_passes"]);
        assert_camera(study.camera_position, &entry["camera_position"], context);
        assert_eq!(
            study.figure_size_multiplier,
            number(&entry["figure_size_multiplier"])
        );
    }
}

/// Evaluate a fixed-node definition with steel tubes `(0.03, 0.003, 210e9)` in every bar.
fn evaluate_fixed_tubes(definition: &TrussApplicationDefinition) -> TrussMappingResult {
    let bars = definition.connectivity().nrows();
    let designs =
        Array1::from_iter((0..bars).flat_map(|_| [0.03, 0.003, 210e9])).insert_axis(Axis(0));
    evaluate_truss_bar_properties_fixed_material(designs.view(), definition, 7850.0, 250e6, None)
        .unwrap()
}

/// Evaluate a movable-node definition at one start with the given bar area and modulus.
fn evaluate_start(
    definition: &TrussApplicationDefinition,
    start: &Array1<f64>,
    area: f64,
    modulus: f64,
) -> TrussMappingResult {
    let designs: Array2<f64> = start.clone().insert_axis(Axis(0));
    evaluate_movable_node_truss(
        designs.view(),
        definition,
        &MovableNodeProperties::new(area, modulus),
    )
    .unwrap()
}

/// Assert that a start lies inside a design box, bounds included.
fn assert_inside(start: &Array1<f64>, design_space: &DesignBox, context: &str) {
    assert_eq!(start.len(), design_space.dimension(), "{context}");
    for ((value, lower), upper) in start
        .iter()
        .zip(design_space.lower())
        .zip(design_space.upper())
    {
        assert!(lower <= value && value <= upper, "{context}: {value}");
    }
}

/// Every one of the 25 catalogue entries is rigid at its start: the structural-rejection column is
/// negative infinity. Movable entries are evaluated at their start with the movable-node evaluator,
/// and the start lies inside every design space. Fixed-node entries are evaluated with steel tubes.
///
/// Regression: a mistyped node or bar that leaves a mechanism, or a start outside its bounds.
#[test]
fn every_catalogue_topology_is_rigid_at_its_initial_design() {
    for name in TrussTopologyName::ALL {
        let topology = truss_topology(name);
        let result = match &topology.design_space {
            None => evaluate_fixed_tubes(&topology.definition),
            Some(design_space) => {
                assert_inside(&topology.initial_design, design_space, name.name());
                evaluate_start(&topology.definition, &topology.initial_design, 1e-4, 210e9)
            }
        };
        assert_eq!(
            result.physical_feasibility[[0, result.physical_feasibility.ncols() - 1]],
            f64::NEG_INFINITY,
            "{}",
            name.name()
        );
    }
    for name in BarPropertyTrussStudyName::ALL {
        let result = evaluate_fixed_tubes(&bar_property_truss_study(name).definition);
        assert_eq!(
            result.physical_feasibility[[0, result.physical_feasibility.ncols() - 1]],
            f64::NEG_INFINITY,
            "{}",
            name.name()
        );
    }
    for name in MovableNodeTrussStudyName::ALL {
        let study = movable_node_truss_study(name);
        assert_inside(
            &study.initial_design,
            &study.displacement_design_space,
            name.name(),
        );
        assert_inside(&study.initial_design, &study.mass_design_space, name.name());
        let result = evaluate_start(
            &study.definition,
            &study.initial_design,
            study.cross_section_area,
            study.young_modulus,
        );
        assert_eq!(
            result.physical_feasibility[[0, 0]],
            f64::NEG_INFINITY,
            "{}",
            name.name()
        );
    }
}

/// `2-bar-planar` equals the two-bar teaching definition with its 60 kN load: same positions,
/// supports (NaN at free coordinates), forces, and connectivity.
///
/// Regression: the library entry and the existing teaching definition drifting apart.
#[test]
fn two_bar_library_entry_equals_the_two_bar_definition() {
    let library = truss_topology(TrussTopologyName::TwoBarPlanar).definition;
    let teaching = two_bar_definition(-60_000.0).unwrap();
    for (actual, expected) in [
        (library.node_positions(), teaching.node_positions()),
        (
            library.prescribed_displacements(),
            teaching.prescribed_displacements(),
        ),
        (library.node_forces(), teaching.node_forces()),
    ] {
        assert_matrix_close(actual.view(), expected.view(), 0.0, 0.0, "2-bar-planar");
    }
    assert_eq!(library.connectivity(), teaching.connectivity());
}

/// Every catalogue name round-trips through `name` and `from_name`. A reference spelling such as
/// `18-Bar-2D` is an input error whose message lists the valid names of that catalogue.
///
/// Regression: aliases creeping back, or a message that does not tell the caller the valid names.
#[test]
fn names_round_trip_and_reject_reference_spellings() {
    for name in TrussTopologyName::ALL {
        assert_eq!(TrussTopologyName::from_name(name.name()).unwrap(), name);
    }
    for name in BarPropertyTrussStudyName::ALL {
        assert_eq!(
            BarPropertyTrussStudyName::from_name(name.name()).unwrap(),
            name
        );
    }
    for name in MovableNodeTrussStudyName::ALL {
        assert_eq!(
            MovableNodeTrussStudyName::from_name(name.name()).unwrap(),
            name
        );
    }
    let messages = [
        (
            TrussTopologyName::from_name("18-Bar-2D").map(|_| ()),
            "18-bar-planar",
        ),
        (
            BarPropertyTrussStudyName::from_name("18-Bar-2D").map(|_| ()),
            "18-bar-planar",
        ),
        (
            MovableNodeTrussStudyName::from_name("18-Bar-2D").map(|_| ()),
            "16-coordinate-planar",
        ),
    ];
    for (result, valid_name) in messages {
        assert!(
            matches!(result, Err(TrussError::InvalidInput(ref message)) if message.contains(valid_name) && message.contains("18-Bar-2D")),
            "{result:?}"
        );
    }
}
