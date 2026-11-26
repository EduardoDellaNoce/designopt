//! Protect the figures of the UAV product-family study: the catalogue hull geometry and the set of figures that
//! one drawing call writes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_applications::{
    QuadrotorCatalogues, QuadrotorComponent, bundled_quadrotor_catalogues,
};
use designopt_core::DesignBox;
use designopt_examples::uav_figures::{
    FamilyKind, FigureCount, FigureSelection, UavFigureInputs, catalogue_hull_vertices,
    cheapest_per_design_count, write_family_figures,
};
use designopt_examples::uav_product_family::{
    CompensationStudy, ComponentFamilySearch, ComponentMetaheuristic, IndependentDesigns,
    SolutionSpaceStep, UavStudyOptions, box_family_design, compensation_study, component_columns,
    component_family_design, independent_designs, metaheuristic_study, qualify_seeds,
    solution_spaces, study_stream,
};
use designopt_examples::uav_seed_search::{UavProblem, uav_problem};
use designopt_plotting::NamedPlot;
use designopt_sso::family::FamilyOptimizationResult;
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

/// The catalogue hull of each bundled component has the vertices that DesignOptPy rebuilds.
///
/// Fixture: `bundled_quadrotor_catalogues()`, the component domains of `uav_problem()`, and
/// `G258-catalogue-hull-vertices.json`, written by DesignOptPy `_catalogue_hull(name, None).vertices` (half-space
/// intersection with SciPy). Expected: the design bounds of the vector equal the domains; the vertex sets are equal:
/// the same count (22, 6, 10, 15, 18), and every vertex lies within `1e-8` of the design width per coordinate of a
/// vertex of the other set, in both directions.
/// Regression: a hull clipped to the design box (the propeller pitch reaches beyond its bound), missing vertices,
/// or duplicate copies of one vertex.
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

/// The results of one small study run, as the binary passes them to the figures.
struct Study {
    problem: UavProblem,
    catalogues: QuadrotorCatalogues,
    spaces: SolutionSpaceStep,
    box_families: Vec<FamilyOptimizationResult>,
    component_families: Vec<ComponentFamilySearch>,
    compensation: CompensationStudy,
    metaheuristic: Vec<ComponentMetaheuristic>,
    independent: IndependentDesigns,
}

impl Study {
    /// Run steps 1 to 4, 6, and 7 with tiny budgets on the synthetic box catalogues.
    ///
    /// Budgets: `UavStudyOptions::fast_first_run()` reduced to 1 iteration per SSO phase with 10 samples, padding 10
    /// to 100, one GA run of population 2 and 2 generations, one compensation seed attempt, and allowances of 50 for
    /// the family, commonality, compensation, recovery, and independent searches; step 4 runs. The study results
    /// hold region caches that cannot be shared between test threads, so each test runs this fixture itself.
    fn run() -> Self {
        let problem = uav_problem().unwrap();
        let catalogues = bound_box_catalogues(&problem);
        let options = UavStudyOptions {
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
        Self {
            problem,
            catalogues,
            spaces,
            box_families,
            component_families,
            compensation,
            metaheuristic,
            independent,
        }
    }

    /// Return the figure inputs of the study.
    fn inputs(&self) -> UavFigureInputs<'_> {
        UavFigureInputs {
            problem: &self.problem,
            catalogues: &self.catalogues,
            spaces: &self.spaces,
            box_families: &self.box_families,
            component_families: &self.component_families,
            compensation: Some(&self.compensation),
            metaheuristic: Some(&self.metaheuristic),
            independent: &self.independent,
        }
    }
}

/// Draw the figures of `inputs` with `selection` and return the figures that the sink received, with the count.
fn draw(inputs: &UavFigureInputs<'_>, selection: FigureSelection) -> (Vec<NamedPlot>, FigureCount) {
    let mut figures = Vec::new();
    let count = write_family_figures(
        inputs,
        &selection,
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

/// Every component gets its summary figures, and each figure is a complete SVG document.
///
/// Fixture: the small study of `Study::run` with step 4 and `FigureSelection::default()`. Expected: the sink
/// receives exactly
/// `component-<k>-<name>/{solution-spaces, cost-vs-number-of-designs, metaheuristic-run-distributions}` for the
/// five components, in component order; each SVG starts with `<svg`; each solution-space figure holds the six tile
/// titles; the motor cost figure has the title `motor: e = -0.01, complexity cost 3.5e+06`; the motor run figure has
/// three histogram panels and the title `motor metaheuristic runs (N = 1, failed = <runs without a finite cost>)`;
/// `FigureCount { summary: 15, case: 0 }`.
/// Regression: a missing summary figure, a case figure without its switch, a figure of another name, a lost tile,
/// or another title number format.
#[test]
fn summary_figures_cover_every_component() {
    let study = Study::run();
    let (figures, count) = draw(&study.inputs(), FigureSelection::default());
    let names: Vec<&str> = figures.iter().map(|figure| figure.name.as_str()).collect();
    let expected: Vec<String> = component_folders()
        .iter()
        .flat_map(|folder| {
            [
                "solution-spaces",
                "cost-vs-number-of-designs",
                "metaheuristic-run-distributions",
            ]
            .map(|name| format!("{folder}/{name}"))
        })
        .collect();
    assert_eq!(names, expected);
    for figure in &figures {
        assert!(figure.plot.svg.starts_with("<svg"), "{}", figure.name);
    }
    for figure in figures
        .iter()
        .filter(|f| f.name.ends_with("/solution-spaces"))
    {
        for title in ["All products", "Indoor", "Spot-sprayer"] {
            assert!(figure.plot.svg.contains(title), "{}: {title}", figure.name);
        }
    }
    assert!(
        figures[1]
            .plot
            .svg
            .contains(">motor: e = -0.01, complexity cost 3.5e+06</text>")
    );
    let motor = &study.metaheuristic[0];
    let failed = motor.runs.len() - motor.statistics.finite_runs;
    let runs = &figures[2].plot.svg;
    assert!(runs.contains(&format!(
        ">motor metaheuristic runs (N = 1, failed = {failed})</text>"
    )));
    // The grid root and its three histogram panels.
    assert_eq!(runs.matches("<svg ").count(), 4);
    assert_eq!(
        count,
        FigureCount {
            summary: 15,
            case: 0
        }
    );
}

/// The cheapest-cost line keeps the smallest finite cost of each design count, in increasing count order.
///
/// Fixture: `[(2, 5.0), (1, 9.0), (2, 4.0), (3, NaN), (3, inf), (1, 9.5)]`. Expected: `[(1, 9.0), (2, 4.0)]`
/// exactly; count 3 has no finite cost and no point. Regression: a nonfinite minimum or an unsorted line.
#[test]
fn cheapest_per_design_count_keeps_the_smallest_finite_cost_of_each_count() {
    let points = [
        (2, 5.0),
        (1, 9.0),
        (2, 4.0),
        (3, f64::NAN),
        (3, f64::INFINITY),
        (1, 9.5),
    ];
    assert_eq!(cheapest_per_design_count(&points), [(1, 9.0), (2, 4.0)]);
    assert!(cheapest_per_design_count(&[]).is_empty());
}

/// The assignment switch adds exactly one figure per searched assignment of each family search.
///
/// Fixture: the small study of `Study::run` with step 4 and `FigureSelection { assignment_figures: true }`.
/// Expected: beside the summary figures of `summary_figures_cover_every_component`, the sink receives exactly one
/// `component-<k>-<name>/<kind>/assignment-<n>` for each candidate `n` (one-based position in the candidates of the
/// family result) with bounds, for the box, component, and compensation families of every component, and none for a
/// candidate without bounds; every name occurs once; `FigureCount::case` equals the number of these names.
/// Regression: an assignment figure for an assignment that had no cost search, a missing one, or a wrong count.
#[test]
fn case_figures_add_one_assignment_figure_per_searched_assignment() {
    let study = Study::run();
    let inputs = study.inputs();
    let (figures, count) = draw(
        &inputs,
        FigureSelection {
            assignment_figures: true,
        },
    );
    let mut expected = Vec::new();
    for (index, folder) in component_folders().iter().enumerate() {
        let families = [
            (FamilyKind::Box, &study.box_families[index]),
            (
                FamilyKind::Component,
                &study.component_families[index].family,
            ),
            (
                FamilyKind::Compensation,
                study.compensation.families()[index],
            ),
        ];
        for (kind, result) in families {
            for (position, candidate) in result.candidates.iter().flatten().enumerate() {
                if candidate.bounds.is_some() {
                    expected.push(format!(
                        "{folder}/{}/assignment-{}",
                        kind.as_str(),
                        position + 1
                    ));
                }
            }
        }
    }
    let mut cases: Vec<&str> = figures
        .iter()
        .map(|figure| figure.name.as_str())
        .filter(|name| name.contains("/assignment-"))
        .collect();
    assert!(!expected.is_empty());
    assert_eq!(cases.len(), count.case);
    assert_eq!(count.case, expected.len());
    cases.sort_unstable();
    expected.sort_unstable();
    assert_eq!(cases, expected);
    assert!(
        figures
            .iter()
            .all(|figure| figure.plot.svg.starts_with("<svg"))
    );
}
