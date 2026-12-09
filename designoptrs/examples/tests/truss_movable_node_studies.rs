//! Protect the movable-node truss studies: requirement limits, the combined score, view angles,
//! the optimization and solution-space studies, their results files, and the spatial figures.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use designopt_core::{
    DeficitConversionPolicy, DesignEvaluator, DesignOptError, MappedDesignEvaluator, score_deficits,
};
use designopt_examples::continuous_area_stiffness::IterationLogLevel;
use designopt_examples::run_results::run_results_document;
use designopt_examples::truss_movable_nodes::{
    MovableNodeComponentMethod, MovableNodeFigureLayers, MovableNodeOptimizationOptions,
    MovableNodeSearchMethod, MovableNodeSearchResult, MovableNodeStudyKind,
    MovableNodeStudyOptions, ROTATION_DURATION, ROTATION_FRAMES_PER_SECOND,
    ROTATION_INITIAL_AZIMUTH, draw_study_trusses, movable_node_layout, movable_node_mapping,
    movable_node_requirement_limits, movable_node_truss_figure, movable_node_view_angles,
    optimization_results_record, optimization_results_settings, run_movable_node_optimization,
    run_movable_node_study, study_results_record, study_results_settings,
    write_movable_node_figure,
};
use designopt_examples::{Capabilities, PANEL_SIZE, RunOptions};
use designopt_plotting::{
    AxesOptions, AzimuthRotationOptions, Camera3d, FigureOptions, Line3d, LineLayer, LinePattern,
    Scene3d, azimuth_rotation_frame,
};
use designopt_truss::{
    MovableNodeProperties, MovableNodeTrussStudyName, evaluate_movable_node_truss,
    movable_node_truss_study,
};
use ndarray::{Array1, Array2, Axis};

/// Read one reference-vector file of this crate as a JSON value.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode one plan number: a JSON number, a nonfinite tag, or the unavailable tag (`None`).
fn number(value: &serde_json::Value) -> Option<f64> {
    if let Some(number) = value.as_f64() {
        return Some(number);
    }
    match (value["state"].as_str(), value["value"].as_str()) {
        (Some("nonfinite"), Some("positive_infinity")) => Some(f64::INFINITY),
        (Some("nonfinite"), Some("negative_infinity")) => Some(f64::NEG_INFINITY),
        (Some("nonfinite"), Some("nan")) => Some(f64::NAN),
        (Some("unavailable"), _) => None,
        _ => panic!("unknown number tag {value}"),
    }
}

/// Decode a JSON array of plan numbers, every entry available.
fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| number(entry).unwrap())
        .collect()
}

/// Return the sorted keys of a JSON object.
fn sorted_keys(value: &serde_json::Value) -> Vec<&str> {
    let mut keys: Vec<&str> = value
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    keys
}

/// Return whether two values agree within a relative tolerance; infinities and zeros compare exactly.
fn close(actual: f64, expected: f64, relative: f64) -> bool {
    if !expected.is_finite() || expected == 0.0 {
        actual == expected
    } else {
        (actual - expected).abs() <= relative * expected.abs()
    }
}

/// The initial responses and the limits of the three study kinds agree with DesignOptPy.
#[test]
fn requirement_limits_match_the_reference_vector() {
    let vectors = reference_vector("G248-movable-node-requirement-limits.json");
    let cases = vectors["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 3);
    for case in cases {
        let name = case["topology"].as_str().unwrap();
        let study = movable_node_truss_study(MovableNodeTrussStudyName::from_name(name).unwrap());
        assert_eq!(
            study.initial_design.to_vec(),
            numbers(&case["initial_design"])
        );
        let mut mapping = movable_node_mapping(&study);
        let response = mapping(study.initial_design.view().insert_axis(Axis(0))).unwrap();
        let computed = response.performance_measure().row(0).to_owned();
        let expected = numbers(&case["initial_performance"]);
        assert_eq!(computed.len(), expected.len(), "{name}");
        // A bar without force has a stress of rounding size (about 1e-13 MPa) whose digits differ
        // between the two sparse solvers, so the stresses compare relative to the largest stress.
        let stress_scale = expected[2..].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (index, (actual, wanted)) in computed.iter().zip(&expected).enumerate() {
            let agrees = if index < 2 {
                close(*actual, *wanted, 1e-10)
            } else {
                (actual - wanted).abs() <= 1e-10 * stress_scale
            };
            assert!(agrees, "{name} response {index}: {actual} against {wanted}");
        }
        let names: Vec<String> = case["performance_names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry.as_str().unwrap().to_string())
            .collect();
        let mut properties =
            MovableNodeProperties::new(study.cross_section_area, study.young_modulus);
        properties.density = Some(study.density.into());
        let evaluated = evaluate_movable_node_truss(
            study.initial_design.view().insert_axis(Axis(0)),
            &study.definition,
            &properties,
        )
        .unwrap();
        assert_eq!(evaluated.performance_names, names, "{name}");
        for kind in MovableNodeStudyKind::ALL {
            let (lower, upper) = movable_node_requirement_limits(computed.view(), kind).unwrap();
            let limits = &case["limits"][kind.name()];
            for (actual, vector) in [(&lower, &limits["lower"]), (&upper, &limits["upper"])] {
                for (index, (value, wanted)) in actual.iter().zip(numbers(vector)).enumerate() {
                    // A finite nonzero limit equals the response, computed here and in the vector.
                    if wanted.is_finite() && wanted != 0.0 {
                        assert_eq!(*value, computed[index], "{name} {}", kind.name());
                        assert_eq!(wanted, expected[index], "{name} {}", kind.name());
                    } else {
                        assert_eq!(*value, wanted, "{name} {}", kind.name());
                    }
                }
            }
        }
    }
    let study = movable_node_truss_study(MovableNodeTrussStudyName::TwoCoordinatePlanar);
    assert_eq!(movable_node_layout(&study).unwrap().indices(), [vec![0, 1]]);
}

/// The combined evaluator gives the DesignOptPy responses, deficits, labels, and default scores.
#[test]
fn combined_score_matches_the_reference_vector() {
    let vectors = reference_vector("G249-movable-node-combined-score.json");
    let study = movable_node_truss_study(MovableNodeTrussStudyName::FourCoordinatePlanar);
    let mut mapping = movable_node_mapping(&study);
    let initial = mapping(study.initial_design.view().insert_axis(Axis(0)))
        .unwrap()
        .performance_measure()
        .row(0)
        .to_owned();
    for (actual, wanted) in initial.iter().zip(numbers(&vectors["initial_performance"])) {
        assert!(close(*actual, wanted, 1e-10));
    }
    let (lower, upper) =
        movable_node_requirement_limits(initial.view(), MovableNodeStudyKind::DisplacementAndMass)
            .unwrap();
    let mut evaluator = MappedDesignEvaluator::new(
        movable_node_mapping(&study),
        DeficitConversionPolicy {
            lower_limit: Some(lower),
            upper_limit: Some(upper),
            ..Default::default()
        },
        DeficitConversionPolicy::default(),
    )
    .unwrap();
    let cases = vectors["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 5);
    let rows: Vec<f64> = cases
        .iter()
        .flat_map(|case| numbers(&case["design"]))
        .collect();
    let designs = Array2::from_shape_vec((cases.len(), 4), rows).unwrap();
    let responses = mapping(designs.view()).unwrap();
    let evaluation = evaluator.evaluate(designs.view()).unwrap();
    let (labels, scores) = score_deficits(evaluation.performance_deficit().view(), None).unwrap();
    for (row, case) in cases.iter().enumerate() {
        let name = case["name"].as_str().unwrap();
        let checks = [
            (responses.performance_measure()[[row, 0]], "displacement"),
            (responses.performance_measure()[[row, 1]], "mass"),
            (
                evaluation.performance_deficit()[[row, 0]],
                "displacement_deficit",
            ),
            (evaluation.performance_deficit()[[row, 1]], "mass_deficit"),
            (
                evaluation.physical_feasibility_deficit()[[row, 0]],
                "structural_deficit",
            ),
            (scores[row], "score"),
        ];
        for (actual, key) in checks {
            let wanted = number(&case[key]).unwrap();
            assert!(
                close(actual, wanted, 1e-9),
                "{name} {key}: {actual} against {wanted}"
            );
        }
        assert_eq!(labels[row], case["label"].as_bool().unwrap(), "{name}");
    }
}

/// The objectives equal the model responses, and the combined problem starts at the displacement design.
#[test]
fn optimization_reports_model_responses_and_starts_the_combined_problem_at_the_displacement_design()
{
    let options = MovableNodeOptimizationOptions {
        topology: MovableNodeTrussStudyName::FourCoordinatePlanar,
        max_iterations: Some(10),
        ..MovableNodeOptimizationOptions::default()
    };
    let lesson = run_movable_node_optimization(&options).unwrap();
    let study = &lesson.study;
    let mut mapping = movable_node_mapping(study);
    let checks = [
        (&lesson.displacement, 0, &study.displacement_design_space),
        (&lesson.mass, 1, &study.mass_design_space),
        (&lesson.combined, 0, &study.displacement_design_space),
    ];
    for (result, column, space) in checks {
        for ((value, low), high) in result.design.iter().zip(space.lower()).zip(space.upper()) {
            assert!(*value >= low - 1e-10 && *value <= high + 1e-10);
        }
        if std::ptr::eq(result, &lesson.combined) {
            continue;
        }
        let response = mapping(result.design.view().insert_axis(Axis(0))).unwrap();
        let objective = result.objective.expect("an evaluated design");
        assert!(close(
            objective,
            response.performance_measure()[[0, column]],
            1e-10
        ));
    }
    assert_eq!(lesson.combined_start_design, lesson.displacement.design);
    let initial = &lesson.initial_performance;
    let performance = &lesson.combined_performance;
    // In the range `y >= y0 / 2`, the relative deficit is `y / y0 - 1`. The score is
    // `-sqrt(product of the margins)` for nonnegative margins, else the norm of the positive deficits.
    assert!(performance[0] >= initial[0] / 2.0 && performance[1] >= initial[1] / 2.0);
    let margins: Array1<f64> = (0..2).map(|i| 1.0 - performance[i] / initial[i]).collect();
    let expected = if margins.iter().all(|m| *m >= 0.0) {
        -(margins[0] * margins[1]).sqrt()
    } else {
        margins
            .iter()
            .map(|m| (-m).max(0.0).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let score = lesson.combined.objective.expect("an evaluated design");
    assert!((score - expected).abs() <= 1e-10 * expected.abs() + 1e-15);

    let record = optimization_results_record(&lesson);
    let problems = record["problems"].as_array().unwrap();
    let kinds: Vec<&str> = problems
        .iter()
        .map(|problem| problem["problem"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["displacement", "mass", "displacement-and-mass"]);
    let results = [&lesson.displacement, &lesson.mass, &lesson.combined];
    for (problem, result) in problems.iter().zip(results) {
        assert_eq!(number(&problem["objective"]), result.objective);
    }
    let document = run_results_document(
        "application_truss_movable_node_optimization",
        0.0,
        optimization_results_settings(&options, true),
        record,
    )
    .unwrap();
    assert_eq!(
        sorted_keys(&document["settings"]),
        [
            "max_evaluations",
            "max_iterations",
            "rotating_views",
            "seed",
            "solver",
            "topology"
        ]
    );
}

/// The study runs the enabled studies in order with their methods and limits; the results file holds them.
#[test]
fn movable_node_study_runs_the_enabled_studies_and_methods() {
    // The DesignOptPy integration case without reference searches.
    let options = MovableNodeStudyOptions {
        topology: MovableNodeTrussStudyName::TwoCoordinatePlanar,
        studies: vec![
            MovableNodeStudyKind::Mass,
            MovableNodeStudyKind::Displacement,
        ],
        component_methods: vec![MovableNodeComponentMethod::Planar],
        number_samples: Some(10),
        maximum_iterations_per_phase: Some(1),
        minimum_padding: 10,
        maximum_padding: 100,
        random_truss_count: Some(1),
        iteration_log: IterationLogLevel::Off,
        ..MovableNodeStudyOptions::default()
    };
    let study = run_movable_node_study(&options).unwrap();
    let kinds: Vec<_> = study.studies.iter().map(|run| run.kind).collect();
    assert_eq!(
        kinds,
        [
            MovableNodeStudyKind::Displacement,
            MovableNodeStudyKind::Mass
        ]
    );
    assert_eq!(study.component_layout.indices(), [vec![0, 1]]);
    assert!(close(
        study.initial_performance[0],
        0.0051778629031528235,
        1e-12
    ));
    assert!(close(
        study.initial_performance[1],
        0.0005220471008800214,
        1e-12
    ));
    for run in &study.studies {
        let methods: Vec<_> = run.searches.iter().map(|search| search.method).collect();
        assert_eq!(
            methods,
            [
                MovableNodeSearchMethod::Box,
                MovableNodeSearchMethod::Planar
            ]
        );
        match (&run.searches[0].result, &run.searches[1].result) {
            (
                MovableNodeSearchResult::Box(box_result),
                MovableNodeSearchResult::Components(planar),
            ) => {
                assert_eq!(box_result.candidate_box.dimension(), 2);
                assert_eq!(planar.candidate_regions.len(), 1);
            }
            _ => panic!("the study must hold a box search and a component search"),
        }
    }
    let displacement = &study.studies[0];
    let count = displacement.performance_lower.len();
    assert_eq!(count, study.initial_performance.len());
    assert_eq!(
        displacement
            .performance_lower
            .slice_axis(Axis(0), (0..2).into())
            .to_vec(),
        [0.0, 0.0]
    );
    assert!(
        displacement
            .performance_lower
            .iter()
            .skip(2)
            .all(|v| *v == f64::NEG_INFINITY)
    );
    assert_eq!(
        displacement.performance_upper[0],
        study.initial_performance[0]
    );
    assert!(
        displacement
            .performance_upper
            .iter()
            .skip(1)
            .all(|v| *v == f64::INFINITY)
    );
    let trusses = draw_study_trusses(displacement, &study.component_layout, 1, options.seed)
        .unwrap()
        .expect("a sampled truss");
    assert_eq!(trusses.method, MovableNodeSearchMethod::Planar);
    assert_eq!(trusses.designs.dim(), (1, 2));

    let record = study_results_record(&study, &vec![None; study.studies.len()]).unwrap();
    let studies = record["studies"].as_array().unwrap();
    let kinds: Vec<&str> = studies
        .iter()
        .map(|entry| entry["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["displacement", "mass"]);
    for (entry, run) in studies.iter().zip(&study.studies) {
        let searches = entry["searches"].as_array().unwrap();
        let methods: Vec<&str> = searches
            .iter()
            .map(|search| search["method"].as_str().unwrap())
            .collect();
        let expected: Vec<&str> = run
            .searches
            .iter()
            .map(|search| search.method.name())
            .collect();
        assert_eq!(methods, expected);
        assert_eq!(
            number(&searches[0]["normalized_measure"]),
            run.searches[0].normalized_measure
        );
        assert_eq!(
            entry["sampled_method"],
            serde_json::json!({"state": "unavailable"})
        );
        assert!(searches[0].get("box").is_some());
        assert!(searches[1].get("box").is_none());
    }
    assert!(matches!(
        study_results_record(&study, &[None]),
        Err(DesignOptError::InvalidInput(_))
    ));
    let document = run_results_document(
        "application_truss_movable_node_solution_spaces",
        0.0,
        study_results_settings(&options, &study.study, false, true),
        record,
    )
    .unwrap();
    assert_eq!(
        sorted_keys(&document["settings"]),
        [
            "case_figures",
            "component_methods",
            "maximum_function_evaluations",
            "maximum_padding",
            "minimum_padding",
            "number_samples",
            "random_truss_count",
            "reference_max_iterations",
            "reference_population_size",
            "reference_searches",
            "rotating_views",
            "seed",
            "start_components_from_box",
            "studies",
            "topology",
            "trimming_passes",
            "validation_samples",
            "validation_seed"
        ]
    );
}

/// The static view angles of the spatial entries and the rotation schedule agree with DesignOptPy.
#[test]
fn view_angles_match_the_reference_vector() {
    let vectors = reference_vector("G250-movable-node-view-angles.json");
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["topology"].as_str().unwrap();
        let study = movable_node_truss_study(MovableNodeTrussStudyName::from_name(name).unwrap());
        let angles = movable_node_view_angles(&study);
        match (number(&case["azimuth"]), number(&case["elevation"])) {
            (Some(azimuth), Some(elevation)) => {
                let (actual_azimuth, actual_elevation) = angles.expect("a view");
                assert!((actual_azimuth - azimuth).abs() <= 1e-12, "{name}");
                assert!((actual_elevation - elevation).abs() <= 1e-12, "{name}");
            }
            _ => assert!(angles.is_none(), "{name}"),
        }
    }
    let rotation = &vectors["rotation"];
    assert_eq!(
        number(&rotation["initial_azimuth"]),
        Some(ROTATION_INITIAL_AZIMUTH)
    );
    let options = AzimuthRotationOptions {
        initial_azimuth: Some(ROTATION_INITIAL_AZIMUTH),
        duration: ROTATION_DURATION,
        frames_per_second: ROTATION_FRAMES_PER_SECOND,
        ..AzimuthRotationOptions::default()
    };
    assert_eq!(
        options.frame_count().unwrap() as u64,
        rotation["frame_count"].as_u64().unwrap()
    );
    let scene = Scene3d {
        lines: vec![Line3d {
            points: [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            color: designopt_plotting::style::BLUE,
            width: 1.0,
            pattern: LinePattern::Solid,
            opacity: 1.0,
            layer: LineLayer::Data,
        }],
        ..Scene3d::default()
    };
    let frames = rotation["frames"].as_array().unwrap();
    for (frame, azimuth) in frames.iter().zip(numbers(&rotation["azimuths"])) {
        let frame = frame.as_u64().unwrap() as usize;
        let view = azimuth_rotation_frame(
            &scene,
            &Camera3d::default(),
            &options,
            &FigureOptions::default(),
            &AxesOptions::default(),
            frame,
        )
        .unwrap();
        assert!((view.camera.azimuth - azimuth.rem_euclid(360.0)).abs() <= 1e-12);
    }
}

/// A spatial figure returns its static view, its rotation scene, and the catalogue camera at the square entry size.
#[test]
fn spatial_figure_has_a_scene_and_a_camera() {
    let study = movable_node_truss_study(MovableNodeTrussStudyName::NineCoordinateSpatial);
    let initial = study.initial_design.to_vec();
    let figure = movable_node_truss_figure(
        &study,
        &MovableNodeFigureLayers {
            initial_design: Some(&initial),
            ..MovableNodeFigureLayers::default()
        },
    )
    .unwrap();
    assert!(figure.plot.svg.starts_with("<svg "));
    let scene = figure.scene.expect("a scene");
    assert!(scene.lines.len() >= study.definition.connectivity().nrows());
    let camera = figure.camera.expect("a camera");
    let (azimuth, elevation) = movable_node_view_angles(&study).unwrap();
    assert_eq!((camera.azimuth, camera.elevation), (azimuth, elevation));
    assert_eq!(camera.axis_labels[2], "z (mm)");
    // A spatial figure is square, with the panel height as its side.
    let [_, height] = PANEL_SIZE;
    assert_eq!(
        (figure.options.width, figure.options.height),
        (2 * height, 2 * height)
    );
}

/// A unique folder below the system temporary folder, removed on drop, also when a test fails.
struct ScratchFolder(PathBuf);

impl ScratchFolder {
    /// Return a new, not yet created path that no other test or process uses.
    fn new(label: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        Self(std::env::temp_dir().join(format!(
            "designopt-movable-node-{label}-{}-{nonce:x}",
            std::process::id()
        )))
    }
}

impl Drop for ScratchFolder {
    /// Remove every file that the test wrote.
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A camera turn is one half-size GIF, plus SVG frames only for a figure without region layers.
#[test]
fn spatial_figure_rotation_is_a_half_size_gif_plus_frames_without_regions() {
    let study = movable_node_truss_study(MovableNodeTrussStudyName::NineCoordinateSpatial);
    let initial = study.initial_design.to_vec();
    let parent = ScratchFolder::new("rotation");
    let capabilities = Capabilities {
        diagnostics: false,
        figures: true,
    };
    let mut options = RunOptions::new("movable_node_rotation", capabilities);
    options.results_folder = Some(parent.0.clone());
    options.show = false;
    options.log_level = log::max_level();
    let out = options.start().unwrap();
    for (stem, box_layer) in [
        ("Plain", None),
        ("Region", Some(&study.displacement_design_space)),
    ] {
        let mut figure = movable_node_truss_figure(
            &study,
            &MovableNodeFigureLayers {
                initial_design: Some(&initial),
                box_solution_space: box_layer,
                ..MovableNodeFigureLayers::default()
            },
        )
        .unwrap();
        assert_eq!(figure.has_region_layers, box_layer.is_some());
        // A small figure renders the frames fast.
        figure.options.width = 480;
        figure.options.height = 360;
        write_movable_node_figure(&out, stem, &figure, true).unwrap();
    }
    let folder = out.folder().unwrap().to_path_buf();
    out.finish().unwrap();

    let frames = std::fs::read_dir(folder.join("Plain-rotation"))
        .unwrap()
        .filter(|entry| {
            let name = entry.as_ref().unwrap().file_name();
            name.to_string_lossy().ends_with(".svg")
        })
        .count();
    assert_eq!(frames, 150);
    // Each frame would hold every region triangle, so region frames could take gigabytes.
    assert!(!folder.join("Region-rotation").exists());
    for stem in ["Plain", "Region"] {
        let gif = folder.join(format!("{stem}.gif"));
        if cfg!(feature = "gif-export") {
            let bytes = std::fs::read(&gif).unwrap();
            assert_eq!(&bytes[..6], b"GIF89a");
            let size = (
                u16::from_le_bytes([bytes[6], bytes[7]]),
                u16::from_le_bytes([bytes[8], bytes[9]]),
            );
            assert_eq!(size, (240, 180), "{stem}");
            let console = std::fs::read_to_string(folder.join("Console Output.txt")).unwrap();
            let line = format!("GIF: {} (150 frames, 240x180 pixels)", gif.display());
            assert!(console.lines().any(|text| text == line), "{console}");
        } else {
            assert!(!gif.exists(), "{stem}");
        }
    }
    let index = std::fs::read_to_string(folder.join("index.html")).unwrap();
    assert!(index.contains("Plain: one camera turn"), "frame sequence");
    if cfg!(feature = "gif-export") {
        assert!(index.contains("src=\"Plain.gif\"") && index.contains("src=\"Region.gif\""));
    }
}
