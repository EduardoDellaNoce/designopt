//! Protect the figures of the UAV product-family study: the catalogue hull geometry, the set of figures that one
//! drawing call writes, and the display settings that select panels, titles, and sizes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_applications::{
    QuadrotorCatalogues, QuadrotorComponent, bundled_quadrotor_catalogues,
};
use designopt_core::{DesignBox, DesignOptError};
use designopt_examples::uav_figures::{
    FamilyKind, FigureCount, FigureSelection, UavFigureInputs, UavFigureOptions,
    catalogue_hull_vertices, cheapest_per_design_count, write_family_figures,
};
use designopt_examples::uav_product_family::{
    CompensationStudy, ComponentFamilySearch, ComponentMetaheuristic, IndependentDesigns,
    SolutionSpaceStep, UavStudyOptions, box_family_design, compensation_study, component_columns,
    component_family_design, independent_designs, metaheuristic_study, qualify_seeds,
    solution_spaces, study_stream,
};
use designopt_examples::uav_results::UavFigureData;
use designopt_examples::uav_seed_search::{UavProblem, uav_problem};
use designopt_plotting::{FigureFormat, NamedPlot};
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

/// Draw the figures of `inputs` with `selection` and the default display settings, and return the figures that the
/// sink received, with the count.
fn draw(inputs: &UavFigureInputs<'_>, selection: FigureSelection) -> (Vec<NamedPlot>, FigureCount) {
    draw_with(inputs, selection, &UavFigureOptions::default())
}

/// Draw the figures of `inputs` with `selection` and `options`, and return the figures that the sink received, with
/// the count. The figures read the figure data of the study (`UavFigureData::from_study`), as the binary draws them.
fn draw_with(
    inputs: &UavFigureInputs<'_>,
    selection: FigureSelection,
    options: &UavFigureOptions,
) -> (Vec<NamedPlot>, FigureCount) {
    let mut figures = Vec::new();
    let data = UavFigureData::from_study(inputs).unwrap();
    let count = write_family_figures(
        &data,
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

/// The figure data of a study round-trip through their JSON form and draw the same named figures again.
///
/// Fixture: the small study of `Study::run` with step 4 and step 6. `UavFigureData::from_study` builds the data;
/// `from_json(to_json())` reads them back. Expected: the two JSON values are equal (exact `serde_json::Value`
/// equality), and drawing both records with every case figure gives the same figure names in the same order and the
/// same SVG text for each figure.
///
/// Regression: a value of a live run that the JSON form loses, so a redraw draws other figures than the run.
#[test]
fn study_figure_data_round_trips_and_draws_the_same_figures() {
    let study = Study::run();
    let data = UavFigureData::from_study(&study.inputs()).unwrap();
    let value = data.to_json();
    let read = UavFigureData::from_json(&value).unwrap();
    assert_eq!(read.to_json(), value);
    let selection = FigureSelection {
        assignment_figures: true,
        search_metric_figures: true,
    };
    let draw_data = |record: &UavFigureData| -> Vec<(String, String)> {
        let mut figures = Vec::new();
        write_family_figures(
            record,
            &selection,
            &UavFigureOptions::default(),
            &mut |figure| {
                figures.push((figure.name, figure.plot.svg));
                Ok(())
            },
            &mut |_| {},
        )
        .unwrap();
        figures
    };
    let live = draw_data(&data);
    assert!(!live.is_empty());
    assert_eq!(draw_data(&read), live);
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

/// The case switches add one figure per searched assignment and the convergence and work-count figures of each
/// product.
///
/// Fixture: the small study of `Study::run` with step 4 and retained history, and
/// `FigureSelection { assignment_figures: true, search_metric_figures: true }`. Expected: beside the summary figures
/// of `summary_figures_cover_every_component`, the sink receives exactly one
/// `component-<k>-<name>/<kind>/assignment-<n>` for each candidate `n` (one-based position in the candidates of the
/// family result) with bounds, for the box, component, and compensation families of every component, and none for a
/// candidate without bounds. For each product `p` it receives `product-<p>/box/TotalMeasure`,
/// `product-<p>/component/TotalMeasure`, `product-<p>/compensation/TotalMeasure` (`TotalMeasure` is the view that
/// `sso_metric_views` draws for every history with an iteration), and
/// `product-<p>/compensation/evaluations-per-iteration`, before the first summary figure. Every name occurs once,
/// and `FigureCount::case` equals the number of assignment names plus the number of names that start with
/// `product-`.
/// Regression: an assignment figure for an assignment that had no cost search, a missing one, a missing
/// convergence or work-count figure, a convergence figure after the component figures, or a wrong count.
#[test]
fn case_figures_add_assignment_convergence_and_work_count_figures() {
    let study = Study::run();
    let inputs = study.inputs();
    let (figures, count) = draw(
        &inputs,
        FigureSelection {
            assignment_figures: true,
            search_metric_figures: true,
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
    let names: Vec<&str> = figures.iter().map(|figure| figure.name.as_str()).collect();
    let mut cases: Vec<&str> = names
        .iter()
        .copied()
        .filter(|name| name.contains("/assignment-"))
        .collect();
    assert!(!expected.is_empty());
    cases.sort_unstable();
    expected.sort_unstable();
    assert_eq!(cases, expected);
    let products: Vec<&str> = names
        .iter()
        .copied()
        .filter(|name| name.starts_with("product-"))
        .collect();
    for product in 1..=study.problem.variant_names.len() {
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
///
/// Fixture: the small study of `Study::run`, drawn with the default settings and with
/// `UavFigureOptions { metaheuristic_median: false, metaheuristic_runtime: false, cost_parameters_in_title: false }`.
/// Expected, default: the motor run-distribution figure holds the grid root and three panels (four `<svg` roots) and
/// a `Median` line (the run times are always finite); the motor cost title is
/// `motor: e = -0.01, complexity cost 3.5e+06`. Expected, toggled: two panels (three roots), no `Median` text in any
/// figure, and the title `motor: cost against the number of designs`.
/// Regression: a display toggle that does not reach its figure.
#[test]
fn figure_options_select_panels_and_titles() {
    let study = Study::run();
    let inputs = study.inputs();
    let runs = "component-1-motor/metaheuristic-run-distributions";
    let cost = "component-1-motor/cost-vs-number-of-designs";
    let (figures, _) = draw(&inputs, FigureSelection::default());
    assert_eq!(figure(&figures, runs).plot.svg.matches("<svg ").count(), 4);
    assert!(figure(&figures, runs).plot.svg.contains("Median"));
    assert!(
        figure(&figures, cost)
            .plot
            .svg
            .contains(">motor: e = -0.01, complexity cost 3.5e+06</text>")
    );
    let toggled = UavFigureOptions {
        metaheuristic_median: false,
        metaheuristic_runtime: false,
        cost_parameters_in_title: false,
        ..Default::default()
    };
    let (figures, _) = draw_with(&inputs, FigureSelection::default(), &toggled);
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
///
/// Fixture: `UavFigureOptions` with only `figure_size` set. Expected: `[300, 200]`, `[405, 880]`, `[1280, 279]`,
/// `[0, 440]`, and `[20000, 440]` give `InvalidInput`; `None`, `[640, 440]`, and the smallest accepted size
/// `[406, 280]` validate.
/// Regression: a size at which a figure layout, `PlotOptions::validate`, or the grid composition would fail in the
/// middle of a run.
#[test]
fn figure_size_below_the_panel_limits_is_rejected() {
    let sized = |size: Option<[u32; 2]>| UavFigureOptions {
        figure_size: size,
        ..Default::default()
    };
    for size in [[300, 200], [405, 880], [1280, 279], [0, 440], [20_000, 440]] {
        assert!(
            matches!(
                sized(Some(size)).validate(),
                Err(DesignOptError::InvalidInput(_))
            ),
            "{size:?}"
        );
    }
    for size in [None, Some([640, 440]), Some([406, 280])] {
        sized(size).validate().unwrap();
    }
}

/// The base figure size sets the cost figure, keeps the proportions of the other figures, and scales the text.
///
/// Fixture: the small study of `Study::run`, drawn with `figure_size: Some([1280, 880])`, twice the default
/// 640 x 440. Expected: the motor cost figure is 1280 x 880 pixels and its title is drawn at 36 pixels (twice 18);
/// the motor solution-space figure (3D tiles of twice 420 x 460 in two columns and three rows) is 1680 x 2812
/// pixels, 2760 for the tiles and a title band of `36 + 16`, and its grid title is drawn at 36 pixels.
/// `UavFigureOptions::largest_figure_sizes` gives these two sizes, and no drawn solution-space, cost, or
/// run-distribution figure is larger than the size of its kind.
/// Regression: a size that does not reach a figure, swapped width and height, text that does not scale, or a
/// figure-size check whose sizes drift from the drawn figures.
#[test]
fn figure_size_scales_the_figures_and_their_text() {
    let study = Study::run();
    let options = UavFigureOptions {
        figure_size: Some([1280, 880]),
        ..Default::default()
    };
    let (figures, _) = draw_with(&study.inputs(), FigureSelection::default(), &options);
    let cost = &figure(&figures, "component-1-motor/cost-vs-number-of-designs")
        .plot
        .svg;
    assert_eq!(root_size(cost), [1280, 880]);
    assert_eq!(
        text_size(cost, "motor: e = -0.01, complexity cost 3.5e+06"),
        36.0
    );
    let spaces = &figure(&figures, "component-1-motor/solution-spaces")
        .plot
        .svg;
    assert_eq!(root_size(spaces), [2 * 840, 3 * 920 + 52]);
    assert_eq!(
        text_size(spaces, "Component 1: motor solution spaces"),
        36.0
    );
    let largest = options
        .largest_figure_sizes(study.problem.variant_names.len())
        .unwrap();
    assert_eq!(largest[1].1, root_size(spaces));
    assert_eq!(largest[2].1, root_size(cost));
    for (folder, component) in component_folders().iter().zip(QuadrotorComponent::all()) {
        let spaces_kind = if component.dimension() == 3 { 1 } else { 0 };
        for (name, kind) in [
            ("solution-spaces", spaces_kind),
            ("cost-vs-number-of-designs", 2),
            ("metaheuristic-run-distributions", 4),
        ] {
            let drawn = root_size(&figure(&figures, &format!("{folder}/{name}")).plot.svg);
            let [width, height] = largest[kind].1;
            assert!(drawn[0] <= width && drawn[1] <= height, "{folder}/{name}");
        }
    }
}

/// With PNG copies, a figure size whose largest figure exceeds the PNG raster limits is rejected before the study
/// runs, and the message names the largest size of the same proportions; SVG-only settings keep the size.
///
/// Fixture: `UavFigureOptions` with `figure_size: Some([1920, 1320])` (three times the default) and the five
/// products of the quadrotor study. There, the 2D solution-space figure is 3780 x 2230 pixels, and its PNG copy at
/// 1.5 raster pixels per SVG pixel (5670 x 3345) holds more than 16,777,216 pixels.
/// Expected: `[Svg]` validates; `[Svg, Png]` gives `InvalidInput` that names the 2D solution-space figure and
/// `1609x1106`; `[1609, 1106]` and the default size validate with PNG, and the next size of these proportions,
/// `[1610, 1107]`, does not (its 3D solution-space figure needs a PNG copy of 3171 x 5300 pixels).
/// Regression: a run with PNG copies that fails at its first solution-space figure after the whole study, or a
/// message that names a size that is not the largest one that fits.
#[test]
fn png_figure_size_above_the_raster_limits_is_rejected() {
    let sized = |size: Option<[u32; 2]>| UavFigureOptions {
        figure_size: size,
        ..Default::default()
    };
    let svg = [FigureFormat::Svg];
    let png = [FigureFormat::Svg, FigureFormat::Png];
    let products = uav_problem().unwrap().variant_names.len();
    sized(Some([1920, 1320]))
        .validate_formats(&svg, products)
        .unwrap();
    let Err(DesignOptError::InvalidInput(message)) =
        sized(Some([1920, 1320])).validate_formats(&png, products)
    else {
        panic!("figure_size 1920x1320 with PNG copies must be an input error");
    };
    assert!(
        message.contains("two-coordinate component is 3780x2230 pixels")
            && message.contains("is 1609x1106"),
        "{message}"
    );
    for size in [None, Some([1609, 1106])] {
        sized(size).validate_formats(&png, products).unwrap();
    }
    assert!(
        sized(Some([1610, 1107]))
            .validate_formats(&png, products)
            .is_err()
    );
}
