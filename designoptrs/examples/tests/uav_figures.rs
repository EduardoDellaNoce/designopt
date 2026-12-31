//! Protect the figures of the UAV product-family study: the catalogue hull geometry, the set of figures that one
//! drawing call writes, and the display settings that select panels, titles, and sizes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;
use std::sync::LazyLock;

use designopt_core::{DesignBox, DesignOptError};
use designopt_examples::applications::{QuadrotorComponent, bundled_quadrotor_catalogues};
use designopt_examples::uav_figures::{
    FamilyKind, FigureCount, FigureSelection, UavFigureInputs, UavFigureOptions,
    catalogue_hull_vertices, cheapest_per_design_count, write_family_figures,
};
use designopt_examples::uav_product_family::{
    UavStudyOptions, box_family_design, compensation_study, component_columns,
    component_family_design, independent_designs, metaheuristic_study, qualify_seeds,
    solution_spaces, study_stream,
};
use designopt_examples::uav_results::UavFigureData;
use designopt_examples::uav_seed_search::uav_problem;
use designopt_plotting::NamedPlot;
use ndarray::{Array1, Array2, Axis};

#[path = "fixtures/uav_catalogues.rs"]
mod uav_catalogues;
use uav_catalogues::bound_box_catalogues;

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

/// Return the rows of a JSON matrix.
fn rows(value: &serde_json::Value) -> Vec<Vec<f64>> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        })
        .collect()
}

/// The catalogue hull of each bundled component has the vertices that DesignOptPy rebuilds, unclipped.
#[test]
fn catalogue_hull_vertices_match_the_reference_vector() {
    let vector = reference_vector("G258-catalogue-hull-vertices.json");
    let problem = uav_problem().unwrap();
    let catalogues = bundled_quadrotor_catalogues().unwrap();
    let components = vector["components"].as_array().unwrap();
    assert_eq!(components.len(), 5);
    for (component, expected) in QuadrotorComponent::all().iter().zip(components) {
        let columns = component_columns(*component);
        let domain = DesignBox::new(
            problem.design_space.lower().select(Axis(0), &columns),
            problem.design_space.upper().select(Axis(0), &columns),
        )
        .unwrap();
        assert_eq!(
            expected["name"].as_str().unwrap(),
            format!("{component:?}").to_lowercase()
        );
        let bounds = |key: &str| -> Vec<f64> {
            expected[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        };
        assert_eq!(bounds("design_lower"), domain.lower().to_vec());
        assert_eq!(bounds("design_upper"), domain.upper().to_vec());
        let width = domain.lengths();
        // DesignOptPy writes the vertices with a SciPy half-space intersection. Equal counts and
        // two-way nearness rule out missing and duplicate vertices. The propeller pitch reaches
        // beyond its design bound, so a hull clipped to the design box fails.
        let reference = rows(&expected["vertices"]);
        let vertices = catalogue_hull_vertices(catalogues.hull(*component), &domain).unwrap();
        assert_eq!(vertices.nrows(), reference.len(), "{component:?}");
        let near = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .zip(&width)
                .all(|((x, y), w)| (x - y).abs() <= 1e-8 * w)
        };
        for row in vertices.rows() {
            assert!(
                reference
                    .iter()
                    .any(|other| near(row.as_slice().unwrap(), other)),
                "{component:?}: {row} is no reference vertex"
            );
        }
        for other in &reference {
            assert!(
                vertices
                    .rows()
                    .into_iter()
                    .any(|row| near(row.as_slice().unwrap(), other)),
                "{component:?}: reference vertex {other:?} is missing"
            );
        }
    }
}

/// Keep the expected labels and names independent of the figure data conversion.
struct Study {
    data: UavFigureData,
    products: usize,
    failed_motor_runs: usize,
    assignments: Vec<String>,
}

// Test threads can share the immutable figure data. The live region caches stay on the creating thread.
static STUDY: LazyLock<Study> = LazyLock::new(Study::run);

impl Study {
    /// Run steps 1 to 4, 6, and 7 with tiny budgets on the synthetic box catalogues.
    fn run() -> Self {
        let problem = uav_problem().unwrap();
        let catalogues = bound_box_catalogues(&problem);
        let mut options = UavStudyOptions {
            use_compensation: true,
            maximum_iterations: 1,
            number_samples: 10,
            minimum_padding: 10,
            maximum_padding: 100,
            number_metaheuristic_runs: 1,
            metaheuristic_population_size: 2,
            metaheuristic_generations: 2,
            compensation_seed_maximum_attempts: Some(1),
            family_maximum_evaluations: Some(50),
            commonality_maximum_evaluations: 50,
            compensation_maximum_evaluations: 50,
            recovery_maximum_evaluations: 50,
            individual_maximum_evaluations: Some(50),
            ..UavStudyOptions::fast_first_run()
        };
        let seeds = qualify_seeds(&problem, &catalogues, &options.seed_repair).unwrap();
        // The stored seeds already qualify. Limit repairs of the extra random starts.
        options.seed_repair.solver.common.max_iterations = 4;

        let spaces = solution_spaces(
            &problem,
            &catalogues,
            seeds.seeds.view(),
            &options,
            0,
            &mut |_| {},
        )
        .unwrap();
        let mut rng = study_stream(options.random_seed);
        let box_families =
            box_family_design(&problem, &catalogues, &spaces.boxes(), &options, &mut rng).unwrap();
        let regions = spaces.regions();
        let component_families = component_family_design(
            &problem,
            &catalogues,
            &regions,
            &QuadrotorComponent::all(),
            &options,
            &mut rng,
        )
        .unwrap();
        let compensation = compensation_study(
            &problem,
            &catalogues,
            seeds.seeds.view(),
            &options,
            &mut rng,
            0,
            &mut |_| {},
        )
        .unwrap();
        let metaheuristic = metaheuristic_study(
            &problem,
            &catalogues,
            &regions,
            &[None; 5],
            &options,
            &mut |_| {},
        )
        .unwrap();
        let all_rows = |designs: &Array2<f64>| -> Vec<Option<Array1<f64>>> {
            designs
                .rows()
                .into_iter()
                .map(|row| Some(row.to_owned()))
                .collect()
        };
        let starts = [("seed".to_string(), all_rows(&seeds.seeds))];
        let independent =
            independent_designs(&problem, &catalogues, &starts, &options, &mut |_| {}).unwrap();
        let data = UavFigureData::from_study(&UavFigureInputs {
            problem: &problem,
            catalogues: &catalogues,
            spaces: &spaces,
            box_families: &box_families,
            component_families: &component_families,
            compensation: Some(&compensation),
            metaheuristic: Some(&metaheuristic),
            independent: &independent,
        })
        .unwrap();
        let mut assignments = Vec::new();
        for (index, folder) in component_folders().iter().enumerate() {
            let families = [
                (FamilyKind::Box, &box_families[index]),
                (FamilyKind::Component, &component_families[index].family),
                (FamilyKind::Compensation, compensation.families()[index]),
            ];
            for (kind, result) in families {
                for (position, candidate) in result.candidates.iter().flatten().enumerate() {
                    // A candidate without bounds had no cost search and gets no figure.
                    if candidate.bounds.is_some() {
                        assignments.push(format!(
                            "{folder}/{}/assignment-{}",
                            kind.as_str(),
                            position + 1
                        ));
                    }
                }
            }
        }
        assignments.sort_unstable();
        let motor = &metaheuristic[0];
        Self {
            data,
            products: problem.variant_names.len(),
            failed_motor_runs: motor.runs.len() - motor.statistics.finite_runs,
            assignments,
        }
    }
}

/// Draw the selected figures and collect their reported counts.
fn draw(
    data: &UavFigureData,
    selection: FigureSelection,
    options: &UavFigureOptions,
) -> (Vec<NamedPlot>, FigureCount) {
    let mut figures = Vec::new();
    let count = write_family_figures(
        data,
        &selection,
        options,
        &mut |figure| {
            figures.push(figure);
            Ok(())
        },
        &mut |_| {},
    )
    .unwrap();
    (figures, count)
}

/// Return the folder name of each component: `component-<k>-<name>`.
fn component_folders() -> Vec<String> {
    QuadrotorComponent::all()
        .iter()
        .enumerate()
        .map(|(index, component)| {
            format!(
                "component-{}-{}",
                index + 1,
                format!("{component:?}").to_lowercase()
            )
        })
        .collect()
}

/// Every component gets exactly its summary figures, with their titles, and no case figure without its switch.
#[test]
fn summary_figures_cover_every_component() {
    let (figures, count) = draw(
        &STUDY.data,
        FigureSelection::default(),
        &UavFigureOptions::default(),
    );
    let names: Vec<&str> = figures.iter().map(|figure| figure.name.as_str()).collect();
    let products = STUDY.products;
    let expected: Vec<String> = component_folders()
        .iter()
        .flat_map(|folder| {
            std::iter::once("solution-spaces-all-products".to_string())
                .chain((1..=products).map(|p| format!("solution-spaces-product-{p}")))
                .chain(
                    [
                        "cost-vs-number-of-designs",
                        "metaheuristic-run-distributions",
                    ]
                    .map(String::from),
                )
                .map(move |name| format!("{folder}/{name}"))
        })
        .collect();
    assert_eq!(names, expected);
    for figure in &figures {
        assert!(figure.plot.svg.starts_with("<svg"), "{}", figure.name);
    }
    let motor_spaces = "Component 1: motor solution spaces";
    for (name, title) in [
        ("solution-spaces-all-products", "all products"),
        ("solution-spaces-product-1", "Indoor"),
        ("solution-spaces-product-5", "Spot-sprayer"),
    ] {
        let svg = &figure(&figures, &format!("component-1-motor/{name}"))
            .plot
            .svg;
        assert!(
            svg.contains(&format!(">{motor_spaces}, {title}</text>")),
            "{name}"
        );
    }
    assert!(
        figure(&figures, "component-1-motor/cost-vs-number-of-designs")
            .plot
            .svg
            .contains(">motor: e = -0.01, complexity cost 3.5e+06</text>")
    );
    let failed = STUDY.failed_motor_runs;
    let runs = &figure(
        &figures,
        "component-1-motor/metaheuristic-run-distributions",
    )
    .plot
    .svg;
    assert!(runs.contains(&format!(
        ">motor metaheuristic runs (N = 1, failed = {failed})</text>"
    )));
    // The grid root and its three histogram panels.
    assert_eq!(runs.matches("<svg ").count(), 4);
    assert!(runs.contains("Median"));
    assert_eq!(
        count,
        FigureCount {
            summary: 5 * (products + 3),
            case: 0
        }
    );
}

/// The cheapest-cost line keeps the smallest finite cost of each design count, in increasing count order.
#[test]
fn cheapest_per_design_count_keeps_the_smallest_finite_cost_of_each_count() {
    let points = [
        (2, 5.0),
        (1, 9.0),
        (2, 4.0),
        // Count 3 has no finite cost, so it has no point.
        (3, f64::NAN),
        (3, f64::INFINITY),
        (1, 9.5),
    ];
    assert_eq!(cheapest_per_design_count(&points), [(1, 9.0), (2, 4.0)]);
    assert!(cheapest_per_design_count(&[]).is_empty());
}

/// The assignment, convergence and work-count figures survive a JSON round trip with identical names and graphics.
#[test]
fn case_figures_cover_the_study_and_round_trip_through_json() {
    let selection = FigureSelection {
        assignment_figures: true,
        search_metric_figures: true,
    };
    let options = UavFigureOptions::default();
    let (figures, count) = draw(&STUDY.data, selection, &options);
    let value = STUDY.data.to_json();
    let read = UavFigureData::from_json(&value).unwrap();
    assert_eq!(read.to_json(), value);
    let (redrawn, read_count) = draw(&read, selection, &options);
    assert_eq!(read_count, count);
    assert_eq!(redrawn.len(), figures.len());
    for (before, after) in figures.iter().zip(redrawn) {
        assert_eq!(before.name, after.name);
        assert_eq!(before.plot.svg, after.plot.svg, "{}", before.name);
    }

    let names: Vec<&str> = figures.iter().map(|figure| figure.name.as_str()).collect();
    let mut cases: Vec<&str> = names
        .iter()
        .copied()
        .filter(|name| name.contains("/assignment-"))
        .collect();
    assert!(!STUDY.assignments.is_empty());
    cases.sort_unstable();
    assert_eq!(cases, STUDY.assignments);
    let products: Vec<&str> = names
        .iter()
        .copied()
        .filter(|name| name.starts_with("product-"))
        .collect();
    for product in 1..=STUDY.products {
        // `sso_metric_views` draws `TotalMeasure` for every history with an iteration.
        for view in [
            "box/TotalMeasure",
            "component/TotalMeasure",
            "compensation/TotalMeasure",
            "compensation/evaluations-per-iteration",
        ] {
            let name = format!("product-{product}/{view}");
            assert!(products.contains(&name.as_str()), "missing {name}");
        }
    }
    let first_summary = names
        .iter()
        .position(|name| name.starts_with("component-"))
        .unwrap();
    assert!(
        names[..first_summary]
            .iter()
            .all(|name| name.starts_with("product-"))
    );
    assert_eq!(products.len(), first_summary);
    assert_eq!(count.case, cases.len() + products.len());
    let mut unique = names.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), names.len());
    assert!(
        figures
            .iter()
            .all(|figure| figure.plot.svg.starts_with("<svg"))
    );
}

/// Return the figure of the given name.
fn figure<'a>(figures: &'a [NamedPlot], name: &str) -> &'a NamedPlot {
    figures
        .iter()
        .find(|figure| figure.name == name)
        .unwrap_or_else(|| panic!("no figure {name}"))
}

/// Return the `width` and `height` of the root element of an SVG document, in pixels.
fn root_size(svg: &str) -> [u32; 2] {
    let root = &svg[..svg.find('>').unwrap()];
    ["width", "height"].map(|name| {
        root.split_once(&format!(" {name}=\""))
            .and_then(|(_, tail)| tail.split_once('"'))
            .and_then(|(value, _)| value.parse().ok())
            .unwrap()
    })
}

/// Return the font size of the first `<text>` element whose content is `text`, in pixels.
fn text_size(svg: &str, text: &str) -> f64 {
    let end = svg
        .find(&format!(">{text}</text>"))
        .unwrap_or_else(|| panic!("no text {text}"));
    let element = &svg[svg[..end].rfind("<text").unwrap()..end];
    element
        .split_once("font-size=\"")
        .and_then(|(_, tail)| tail.split_once('"'))
        .and_then(|(value, _)| value.parse().ok())
        .unwrap()
}

/// The display toggles reach their figures: the runtime panel, the median lines, and the cost-figure title.
#[test]
fn figure_options_select_panels_and_titles() {
    let runs = "component-1-motor/metaheuristic-run-distributions";
    let cost = "component-1-motor/cost-vs-number-of-designs";
    let toggled = UavFigureOptions {
        metaheuristic_median: false,
        metaheuristic_runtime: false,
        cost_parameters_in_title: false,
        ..Default::default()
    };
    let (figures, _) = draw(&STUDY.data, FigureSelection::default(), &toggled);
    assert_eq!(figure(&figures, runs).plot.svg.matches("<svg ").count(), 3);
    assert!(
        figures
            .iter()
            .all(|figure| !figure.plot.svg.contains("Median"))
    );
    assert!(
        figure(&figures, cost)
            .plot
            .svg
            .contains(">motor: cost against the number of designs</text>")
    );
}

/// A figure size that makes a panel too small or too large is rejected before any figure is drawn.
#[test]
fn figure_size_below_the_panel_limits_is_rejected() {
    let sized = |size: Option<[u32; 2]>| UavFigureOptions {
        figure_size: size,
        ..Default::default()
    };
    for size in [[300, 200], [383, 880], [1280, 319], [0, 396], [20_000, 396]] {
        assert!(
            matches!(
                sized(Some(size)).validate(),
                Err(DesignOptError::InvalidInput(_))
            ),
            "{size:?}"
        );
    }
    // `[384, 320]` is the smallest accepted size.
    for size in [None, Some([640, 396]), Some([384, 320])] {
        sized(size).validate().unwrap();
    }
}

/// The base figure size sets the cost figure, keeps the proportions of the other figures, and scales the text.
#[test]
fn figure_size_scales_the_figures_and_their_text() {
    let options = UavFigureOptions {
        // Twice the default 640 x 396, so the 12-point title (16.67 pixels) doubles.
        figure_size: Some([1280, 792]),
        ..Default::default()
    };
    let (figures, _) = draw(&STUDY.data, FigureSelection::default(), &options);
    let cost = &figure(&figures, "component-1-motor/cost-vs-number-of-designs")
        .plot
        .svg;
    assert_eq!(root_size(cost), [1280, 792]);
    let title = text_size(cost, "motor: e = -0.01, complexity cost 3.5e+06");
    assert!((title - 2.0 * 12.0 * 100.0 / 72.0).abs() < 1e-9, "{title}");
    let spaces = &figure(&figures, "component-1-motor/solution-spaces-all-products")
        .plot
        .svg;
    // The 3D solution space figure is the 640 x 640 square, doubled.
    assert_eq!(root_size(spaces), [1280, 1280]);
    let title = text_size(spaces, "Component 1: motor solution spaces, all products");
    assert!((title - 2.0 * 12.0 * 100.0 / 72.0).abs() < 1e-9, "{title}");
}
