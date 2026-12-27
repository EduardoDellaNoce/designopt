//! Protects the panels, validation, and counts of the point-result views.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::{FigureColumn, FigureShape};
use designopt_plotting::{
    ContourLevels, DesignHistoryData, DesignOptError, DesignVariableSummaryPlotOptions,
    FigureOptions, HistoryRenderer, LandscapeData, ParetoArchiveData, ParetoArchivePlotOptions,
    PointHistoryData, PointResultData, PointResultPlotOptions, ResultPanel,
    ScalarizedObjectiveData, ScalarizedObjectivePlotOptions, design_variable_summaries_svg,
    pareto_archive_svg, point_optimization_results_svg, scalarized_objectives_svg,
};
use ndarray::{Array2, array};
use std::collections::BTreeSet;

/// Parse an SVG document completely and fail on malformed XML.
fn parse(svg: &str) {
    let mut reader = quick_xml::Reader::from_str(svg);
    loop {
        if reader.read_event().unwrap() == quick_xml::events::Event::Eof {
            break;
        }
    }
}

/// Return the horizontal tick label texts: centered text elements without their own font size.
fn horizontal_tick_labels(svg: &str) -> BTreeSet<String> {
    let marker = "text-anchor=\"middle\">";
    svg.match_indices(marker)
        .map(|(start, _)| {
            let text = &svg[start + marker.len()..];
            text[..text.find('<').unwrap()].to_string()
        })
        .collect()
}

/// Return `x^2 + y^2` on the nodes, indexed `[y, x]`.
fn quadratic(x: &[f64], y: &[f64]) -> Array2<f64> {
    Array2::from_shape_fn((y.len(), x.len()), |(j, i)| x[i] * x[i] + y[j] * y[j])
}

fn compact() -> PointResultPlotOptions {
    PointResultPlotOptions {
        make_individual_design_variable_plots: false,
        make_normalized_design_variable_plots: false,
        pairwise_projections: false,
        ..Default::default()
    }
}

/// A two-variable dashboard draws its panels in DesignOptPy order and names only used quantiles.
#[test]
fn two_variable_dashboard_draws_history_contour_and_surface_panels() {
    let iterations = [0.0, 1.0, 2.0];
    let designs = array![[0.8, 0.6], [0.4, 0.3], [0.1, 0.0]];
    let objective = [1.0, 0.25, 0.01];
    let (x, y) = ([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]);
    let field = quadratic(&x, &y);
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &iterations,
            designs: designs.view(),
            objective_values: &objective,
            lower_bounds: &[-1.0, -1.0],
            upper_bounds: &[1.0, 1.0],
            feasible: None,
        },
        landscape: Some(LandscapeData {
            x: &x,
            y: &y,
            objective: Some(field.view()),
            inequality: Vec::new(),
            equality: Vec::new(),
        }),
        gradient: None,
    };
    let style = compact();
    let result = point_optimization_results_svg(&data, &style, &FigureOptions::default()).unwrap();
    assert_eq!(
        result.panels,
        [
            ResultPanel::DesignHistory,
            ResultPanel::ObjectiveHistory,
            ResultPanel::Contour,
            ResultPanel::Surface
        ]
    );
    parse(&result.figure.svg);
    assert!(result.figure.svg.contains("at quantiles"));

    let all = PointResultPlotOptions::default();
    let result = point_optimization_results_svg(&data, &all, &FigureOptions::default()).unwrap();
    assert_eq!(
        result.panels,
        [
            ResultPanel::DesignHistory,
            ResultPanel::ObjectiveHistory,
            ResultPanel::Normalized,
            ResultPanel::NormalizedError,
            ResultPanel::Individual(0),
            ResultPanel::IndividualError(0),
            ResultPanel::Individual(1),
            ResultPanel::IndividualError(1),
            ResultPanel::Pairwise([0, 1]),
            ResultPanel::Contour,
            ResultPanel::Surface
        ]
    );
    parse(&result.figure.svg);

    let explicit = PointResultPlotOptions {
        contour_levels: ContourLevels::Values(vec![0.5, 1.5]),
        ..PointResultPlotOptions::default()
    };
    let result =
        point_optimization_results_svg(&data, &explicit, &FigureOptions::default()).unwrap();
    assert!(!result.figure.svg.contains("quantiles"));
}

/// A single-column dashboard omits the surface by default and draws it on request.
#[test]
fn single_column_dashboard_draws_the_surface_only_on_request() {
    let iterations = [0.0, 1.0];
    let designs = array![[0.8, 0.6], [0.1, 0.0]];
    let (x, y) = ([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]);
    let field = quadratic(&x, &y);
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &iterations,
            designs: designs.view(),
            objective_values: &[1.0, 0.01],
            lower_bounds: &[-1.0, -1.0],
            upper_bounds: &[1.0, 1.0],
            feasible: None,
        },
        landscape: Some(LandscapeData {
            x: &x,
            y: &y,
            objective: Some(field.view()),
            inequality: Vec::new(),
            equality: Vec::new(),
        }),
        gradient: None,
    };
    let single = FigureOptions::with_shape(FigureShape::GoldenLandscape, FigureColumn::Single);
    let panels = |show_surface: Option<bool>| {
        let style = PointResultPlotOptions {
            show_surface,
            ..PointResultPlotOptions::default()
        };
        point_optimization_results_svg(&data, &style, &single)
            .unwrap()
            .panels
    };
    assert!(!panels(None).contains(&ResultPanel::Surface));
    assert!(panels(Some(true)).contains(&ResultPanel::Surface));
}

/// A three-variable dashboard has the two history panels only.
#[test]
fn three_variable_dashboard_has_no_spatial_panels() {
    let designs = array![[0.8, 0.6, 0.1], [0.4, 0.3, 0.2], [0.1, 0.0, 0.3]];
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &[0.0, 1.0, 3.0],
            designs: designs.view(),
            objective_values: &[3.0, 2.0, 1.0],
            lower_bounds: &[-1.0, -1.0, f64::NEG_INFINITY],
            upper_bounds: &[1.0, 1.0, f64::INFINITY],
            feasible: None,
        },
        landscape: None,
        gradient: None,
    };
    let result =
        point_optimization_results_svg(&data, &compact(), &FigureOptions::default()).unwrap();
    assert_eq!(
        result.panels,
        [ResultPanel::DesignHistory, ResultPanel::ObjectiveHistory]
    );
    parse(&result.figure.svg);
}

/// Inconsistent histories and a missing or misplaced landscape are input errors.
#[test]
fn dashboard_rejects_inconsistent_history_and_missing_landscape() {
    let two = array![[0.8, 0.6], [0.4, 0.3], [0.1, 0.0]];
    let three = array![[0.8, 0.6, 0.1], [0.4, 0.3, 0.2], [0.1, 0.0, 0.3]];
    let (x, y) = ([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]);
    let field = quadratic(&x, &y);
    let draw = |designs: &Array2<f64>, iterations: &[f64], objective: &[f64], with_grid: bool| {
        let (lower, upper) = (vec![-1.0; designs.ncols()], vec![1.0; designs.ncols()]);
        let landscape = with_grid.then(|| LandscapeData {
            x: &x,
            y: &y,
            objective: Some(field.view()),
            inequality: Vec::new(),
            equality: Vec::new(),
        });
        let data = PointResultData {
            history: PointHistoryData {
                iterations,
                designs: designs.view(),
                objective_values: objective,
                lower_bounds: &lower,
                upper_bounds: &upper,
                feasible: None,
            },
            landscape,
            gradient: None,
        };
        point_optimization_results_svg(
            &data,
            &PointResultPlotOptions::default(),
            &FigureOptions::default(),
        )
    };
    let results = [
        draw(&two, &[0.0, 1.0, 2.0], &[1.0, 0.5], true),
        draw(&two, &[0.0, 2.0, 2.0], &[1.0, 0.5, 0.2], true),
        draw(&two, &[0.0, 1.0, 2.0], &[1.0, 0.5, 0.2], false),
        draw(&three, &[0.0, 1.0, 2.0], &[1.0, 0.5, 0.2], true),
    ];
    for result in results {
        assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    }
    assert!(draw(&two, &[0.0, 1.0, 2.0], &[1.0, 0.5, 0.2], true).is_ok());
}

/// A missing objective value is skipped and counted, not drawn as a value.
#[test]
fn missing_objective_values_are_skipped_and_counted() {
    let designs = array![[0.8, 0.6, 0.1], [0.4, 0.3, 0.2], [0.1, 0.0, 0.3]];
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &[0.0, 1.0, 2.0],
            designs: designs.view(),
            objective_values: &[3.0, f64::NAN, 1.0],
            lower_bounds: &[-1.0; 3],
            upper_bounds: &[1.0; 3],
            feasible: None,
        },
        landscape: None,
        gradient: None,
    };
    let result = point_optimization_results_svg(
        &data,
        &PointResultPlotOptions::default(),
        &FigureOptions::default(),
    )
    .unwrap();
    assert!(result.figure.skipped >= 1);
    assert!(result.figure.svg.contains("value unavailable (1)"));
    parse(&result.figure.svg);
}

/// Tick-label markup of a logarithmic axis decade `10^k`, as the frame writes it.
const DECADE_LABEL: &str = ">10<tspan baseline-shift=\"super\"";

/// A positive objective history over more than two decades gets a logarithmic objective axis.
#[test]
fn wide_positive_objective_history_gets_a_logarithmic_axis() {
    let designs = array![[0.8, 0.6, 0.1], [0.4, 0.3, 0.2], [0.1, 0.0, 0.3]];
    for (values, logarithmic) in [([1000.0, 10.0, 1.0], true), ([3.0, 2.0, 1.0], false)] {
        let data = PointResultData {
            history: PointHistoryData {
                iterations: &[0.0, 1.0, 2.0],
                designs: designs.view(),
                objective_values: &values,
                lower_bounds: &[-1.0; 3],
                upper_bounds: &[1.0; 3],
                feasible: None,
            },
            landscape: None,
            gradient: None,
        };
        let result = point_optimization_results_svg(
            &data,
            &PointResultPlotOptions::default(),
            &FigureOptions::default(),
        )
        .unwrap();
        let svg = &result.figure.svg;
        // Decade tick labels 10^k show the logarithmic axis; the design history panel has none.
        assert_eq!(
            svg.contains(DECADE_LABEL),
            logarithmic,
            "objective values {values:?}"
        );
        assert!(!svg.contains("a linear axis compresses late progress"));
        parse(svg);
    }
}

/// The stem and logarithmic renderers draw every panel of a full dashboard.
#[test]
fn stem_and_logarithmic_renderers_keep_every_dashboard_panel() {
    let iterations = [0.0, 1.0, 2.0];
    let designs = array![[0.8, 0.6], [0.4, 0.3], [0.1, 0.0]];
    let objective = [1.0, 0.25, 0.01];
    let (x, y) = ([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]);
    let field = quadratic(&x, &y);
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &iterations,
            designs: designs.view(),
            objective_values: &objective,
            lower_bounds: &[-1.0, -1.0],
            upper_bounds: &[1.0, 1.0],
            feasible: None,
        },
        landscape: Some(LandscapeData {
            x: &x,
            y: &y,
            objective: Some(field.view()),
            inequality: Vec::new(),
            equality: Vec::new(),
        }),
        gradient: None,
    };
    let draw = |renderer: HistoryRenderer| {
        let style = PointResultPlotOptions {
            make_individual_design_variable_plots: true,
            make_normalized_design_variable_plots: true,
            line_type: renderer,
            ..PointResultPlotOptions::default()
        };
        point_optimization_results_svg(&data, &style, &FigureOptions::default()).unwrap()
    };
    let expected = draw(HistoryRenderer::Line).panels;
    // With `semilogy`, the fixed ranges [0, 1.05] and [-1, 1] have no logarithmic position,
    // so the panels take automatic ranges instead of an input error.
    for renderer in [HistoryRenderer::Stem, HistoryRenderer::SemilogY] {
        let result = draw(renderer);
        assert_eq!(result.panels, expected, "{}", renderer.as_str());
        parse(&result.figure.svg);
    }
}

/// A logarithmic iteration axis omits and counts the initial row at iteration 0.
#[test]
fn logarithmic_iteration_axis_omits_and_counts_the_initial_row() {
    let designs = array![[0.8, 0.6, 0.1], [0.4, 0.3, 0.2], [0.1, 0.0, 0.3]];
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &[0.0, 1.0, 3.0],
            designs: designs.view(),
            objective_values: &[3.0, 2.0, 1.0],
            lower_bounds: &[-1.0, -1.0, f64::NEG_INFINITY],
            upper_bounds: &[1.0, 1.0, f64::INFINITY],
            feasible: None,
        },
        landscape: None,
        gradient: None,
    };
    let draw = |renderer: HistoryRenderer| {
        let style = PointResultPlotOptions {
            line_type: renderer,
            ..compact()
        };
        point_optimization_results_svg(&data, &style, &FigureOptions::default()).unwrap()
    };
    let (line, logarithmic) = (draw(HistoryRenderer::Line), draw(HistoryRenderer::SemilogX));
    assert_eq!(
        logarithmic.panels,
        [ResultPanel::DesignHistory, ResultPanel::ObjectiveHistory]
    );
    // The initial row of the three design series and of the objective series.
    assert_eq!(logarithmic.figure.skipped, line.figure.skipped + 4);
    assert_eq!(logarithmic.figure.plotted + 4, line.figure.plotted);
    // The figure note counts the initial record once, although four series omit it.
    let note = &logarithmic.figure.svg;
    assert!(note.contains("records shown: 2;"));
    assert!(note.contains("omitted from at least one panel as nonpositive on a log axis: 1"));
    parse(&logarithmic.figure.svg);
}

/// Return the Pareto archive and a population of one archive row, one other row, and one NaN row.
fn pareto_fixture() -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    (
        array![[0.75, 0.1], [0.25, 0.2]],
        array![[0.75, 0.25], [0.25, 0.75]],
        array![[0.0, 1.0], [0.25, 0.75], [f64::NAN, f64::NAN]],
    )
}

/// The Pareto view counts its markers, skips invalid members, and rings no archive row.
#[test]
fn pareto_archive_counts_archive_rows_and_skips_invalid_members() {
    let (designs, objectives, population) = pareto_fixture();
    let data = ParetoArchiveData {
        pareto_designs: designs.view(),
        pareto_objectives: objectives.view(),
        final_population_objectives: Some(population.view()),
        lower_bounds: &[0.0, 0.0],
        upper_bounds: &[1.0, 1.0],
    };
    let plot = pareto_archive_svg(
        &data,
        &ParetoArchivePlotOptions::default(),
        &FigureOptions::default(),
    )
    .unwrap();
    // Two archive markers and one ring in the objective panel, two archive markers in the design
    // panel; the NaN row is skipped.
    assert_eq!((plot.plotted, plot.skipped), (5, 1));
    assert!(plot.svg.contains("final, not archived"));
    parse(&plot.svg);
    let logarithmic = pareto_archive_svg(
        &data,
        &ParetoArchivePlotOptions {
            line_type: HistoryRenderer::SemilogX,
            ..ParetoArchivePlotOptions::default()
        },
        &FigureOptions::default(),
    )
    .unwrap();
    // The ring at f1 = 0 has no position on the logarithmic first-objective axis.
    assert_eq!((logarithmic.plotted, logarithmic.skipped), (4, 2));
    assert!(!logarithmic.svg.contains("final, not archived"));
    // The NaN member and the unplaced ring are named once each, by their own reason.
    assert!(
        logarithmic
            .svg
            .contains("final members outside the archive shown: 0")
    );
    assert!(logarithmic.svg.contains("omitted as nonfinite: 1"));
    assert!(
        logarithmic
            .svg
            .contains("; as nonpositive on a log axis: 1")
    );
    parse(&logarithmic.svg);
}

/// The Pareto view rejects one objective column and an infinite bound that sets a design axis.
#[test]
fn pareto_archive_rejects_one_objective_and_infinite_displayed_bounds() {
    let (designs, objectives, population) = pareto_fixture();
    let one_objective = objectives
        .column(0)
        .to_owned()
        .insert_axis(ndarray::Axis(1));
    let one = pareto_archive_svg(
        &ParetoArchiveData {
            pareto_designs: designs.view(),
            pareto_objectives: one_objective.view(),
            final_population_objectives: None,
            lower_bounds: &[0.0, 0.0],
            upper_bounds: &[1.0, 1.0],
        },
        &ParetoArchivePlotOptions::default(),
        &FigureOptions::default(),
    );
    assert!(matches!(one, Err(DesignOptError::InvalidInput(_))));
    let data = ParetoArchiveData {
        pareto_designs: designs.view(),
        pareto_objectives: objectives.view(),
        final_population_objectives: Some(population.view()),
        lower_bounds: &[0.0, 0.0],
        upper_bounds: &[f64::INFINITY, 1.0],
    };
    let bounded = ParetoArchivePlotOptions {
        use_design_space_as_axis_limits: true,
        ..ParetoArchivePlotOptions::default()
    };
    let rejected = pareto_archive_svg(&data, &bounded, &FigureOptions::default());
    assert!(matches!(
        rejected,
        Err(DesignOptError::InvalidInput(message))
            if message == "use_design_space_as_axis_limits needs finite bounds of the displayed design coordinates"
    ));
    let fitted = pareto_archive_svg(
        &data,
        &ParetoArchivePlotOptions::default(),
        &FigureOptions::default(),
    );
    assert!(fitted.is_ok());
}

/// The visibility switches hide supplied data instead of rejecting it, as in DesignOptPy.
#[test]
fn visibility_switches_hide_supplied_data() {
    let designs = array![[0.8, 0.6], [0.4, 0.3], [0.1, 0.0]];
    let (x, y) = ([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]);
    let field = quadratic(&x, &y);
    let residual = Array2::from_shape_fn((3, 3), |(_, i)| x[i] - 0.25);
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &[0.0, 1.0, 2.0],
            designs: designs.view(),
            objective_values: &[1.0, 0.25, 0.01],
            lower_bounds: &[-1.0, -1.0],
            upper_bounds: &[1.0, 1.0],
            feasible: None,
        },
        landscape: Some(LandscapeData {
            x: &x,
            y: &y,
            objective: Some(field.view()),
            inequality: vec![residual.view()],
            equality: Vec::new(),
        }),
        gradient: None,
    };
    let hidden_constraints = PointResultPlotOptions {
        show_constraints: false,
        ..compact()
    };
    let result =
        point_optimization_results_svg(&data, &hidden_constraints, &FigureOptions::default())
            .unwrap();
    assert_eq!(
        result.panels,
        [
            ResultPanel::DesignHistory,
            ResultPanel::ObjectiveHistory,
            ResultPanel::Contour,
            ResultPanel::Surface
        ]
    );
    assert!(!result.figure.svg.contains("inequality boundary"));
    assert!(!result.figure.svg.contains("infeasible region"));
    parse(&result.figure.svg);

    let constraints_only = PointResultPlotOptions {
        show_contour: false,
        show_surface: Some(false),
        ..compact()
    };
    let result =
        point_optimization_results_svg(&data, &constraints_only, &FigureOptions::default())
            .unwrap();
    assert_eq!(
        result.panels,
        [
            ResultPanel::DesignHistory,
            ResultPanel::ObjectiveHistory,
            ResultPanel::Contour
        ]
    );
    assert!(result.figure.svg.contains("inequality boundary"));
    assert!(!result.figure.svg.contains("at quantiles"));
    parse(&result.figure.svg);

    let (designs, objectives, population) = pareto_fixture();
    let plot = pareto_archive_svg(
        &ParetoArchiveData {
            pareto_designs: designs.view(),
            pareto_objectives: objectives.view(),
            final_population_objectives: Some(population.view()),
            lower_bounds: &[0.0, 0.0],
            upper_bounds: &[1.0, 1.0],
        },
        &ParetoArchivePlotOptions {
            show_population: false,
            ..ParetoArchivePlotOptions::default()
        },
        &FigureOptions::default(),
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (4, 0));
    assert!(!plot.svg.contains("final, not archived"));
    parse(&plot.svg);
}

/// Return the three-variable dashboard input of `three_variable_dashboard_has_no_spatial_panels`.
fn three_variable_history<'a>(designs: &'a Array2<f64>) -> PointResultData<'a> {
    PointResultData {
        history: PointHistoryData {
            iterations: &[0.0, 1.0, 3.0],
            designs: designs.view(),
            objective_values: &[3.0, 2.0, 1.0],
            lower_bounds: &[-1.0, -1.0, f64::NEG_INFINITY],
            upper_bounds: &[1.0, 1.0, f64::INFINITY],
            feasible: None,
        },
        landscape: None,
        gradient: None,
    }
}

/// Pairwise panels follow the selected pairs or every pair; invalid selections are input errors.
#[test]
fn pairwise_panels_follow_selected_pairs() {
    let designs = array![[0.8, 0.6, 0.1], [0.4, 0.3, 0.2], [0.1, 0.0, 0.3]];
    let data = three_variable_history(&designs);
    let draw = |switch: bool, pairs: Option<Vec<[usize; 2]>>| {
        let style = PointResultPlotOptions {
            pairwise_projections: switch,
            selected_pairs: pairs,
            ..compact()
        };
        point_optimization_results_svg(&data, &style, &FigureOptions::default())
    };
    let selected = draw(true, Some(vec![[0, 2]])).unwrap();
    assert_eq!(
        selected.panels,
        [
            ResultPanel::DesignHistory,
            ResultPanel::ObjectiveHistory,
            ResultPanel::Pairwise([0, 2])
        ]
    );
    assert!(selected.figure.svg.contains("recorded objective"));
    parse(&selected.figure.svg);
    let all = draw(true, None).unwrap();
    assert_eq!(
        all.panels[2..],
        [
            ResultPanel::Pairwise([0, 1]),
            ResultPanel::Pairwise([0, 2]),
            ResultPanel::Pairwise([1, 2])
        ]
    );
    for result in [
        draw(false, Some(vec![[0, 2]])),
        draw(true, Some(Vec::new())),
        draw(true, Some(vec![[1, 1]])),
        draw(true, Some(vec![[0, 3]])),
    ] {
        assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    }
    let one = array![[0.5], [0.25], [0.0]];
    let one_variable = PointResultData {
        history: PointHistoryData {
            iterations: &[0.0, 1.0, 2.0],
            designs: one.view(),
            objective_values: &[3.0, 2.0, 1.0],
            lower_bounds: &[-1.0],
            upper_bounds: &[1.0],
            feasible: None,
        },
        landscape: None,
        gradient: None,
    };
    let single = point_optimization_results_svg(
        &one_variable,
        &Default::default(),
        &FigureOptions::default(),
    )
    .unwrap();
    assert!(
        !single
            .panels
            .iter()
            .any(|panel| matches!(panel, ResultPanel::Pairwise(_)))
    );
}

/// A history tick cap labels retained iterations, keeps both ends, and rejects caps below two.
#[test]
fn history_tick_cap_labels_retained_iterations_and_rejects_values_below_two() {
    let designs = array![[0.5], [0.4], [0.2], [0.1]];
    let iterations = [0.0, 1.0, 3.0, 6.0];
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &iterations,
            designs: designs.view(),
            objective_values: &[4.0, 3.0, 2.0, 1.0],
            lower_bounds: &[0.0],
            upper_bounds: &[1.0],
            feasible: None,
        },
        landscape: None,
        gradient: None,
    };
    let draw = |cap: usize, renderer: HistoryRenderer| {
        let style = PointResultPlotOptions {
            maximum_history_ticks: Some(cap),
            line_type: renderer,
            ..PointResultPlotOptions::default()
        };
        point_optimization_results_svg(&data, &style, &FigureOptions::default())
    };
    let labels = |names: &[&str]| names.iter().map(|s| s.to_string()).collect::<BTreeSet<_>>();
    let capped = draw(3, HistoryRenderer::Line).unwrap();
    assert_eq!(
        horizontal_tick_labels(&capped.figure.svg),
        labels(&["0", "3", "6"])
    );
    // A logarithmic iteration axis has no position for the tick at 0.
    let logarithmic = draw(3, HistoryRenderer::SemilogX).unwrap();
    assert_eq!(
        horizontal_tick_labels(&logarithmic.figure.svg),
        labels(&["3", "6"])
    );
    parse(&logarithmic.figure.svg);
    for cap in [1, 0] {
        assert!(matches!(
            draw(cap, HistoryRenderer::Line),
            Err(DesignOptError::InvalidInput(message))
                if message == "maximum_history_ticks must be at least two"
        ));
        let summaries = design_variable_summaries_svg(
            &DesignHistoryData {
                iterations: &iterations,
                designs: designs.view(),
                lower_bounds: &[0.0],
                upper_bounds: &[1.0],
            },
            &DesignVariableSummaryPlotOptions {
                maximum_history_ticks: Some(cap),
                ..DesignVariableSummaryPlotOptions::default()
            },
            &FigureOptions::default(),
        );
        assert!(matches!(summaries, Err(DesignOptError::InvalidInput(_))));
    }
}

/// The per-variable summaries return one three-panel figure per design variable, in order.
#[test]
fn design_variable_summaries_return_one_figure_per_variable() {
    let designs = array![[0.8, 0.6, 0.1], [0.4, 0.3, 0.2], [0.1, 0.0, 0.3]];
    let history = DesignHistoryData {
        iterations: &[0.0, 1.0, 3.0],
        designs: designs.view(),
        lower_bounds: &[-1.0, -1.0, f64::NEG_INFINITY],
        upper_bounds: &[1.0, 1.0, f64::INFINITY],
    };
    let figures = design_variable_summaries_svg(
        &history,
        &DesignVariableSummaryPlotOptions::default(),
        &FigureOptions::default(),
    )
    .unwrap();
    assert_eq!(figures.len(), 3);
    for (k, figure) in figures.iter().enumerate() {
        // Three records in each of the three panels.
        assert_eq!((figure.plotted, figure.skipped), (9, 0), "figure {k}");
        // The default name $x_{k}$: an italic x with the subscript k.
        let name = |k: usize| {
            format!(
                "<tspan font-style=\"italic\">x</tspan><tspan baseline-shift=\"-0.214em\" dx=\"0.081em\" font-size=\"70%\">{k}</tspan>"
            )
        };
        assert!(
            figure
                .svg
                .contains(&format!("final minus current {}", name(k + 1)))
        );
        parse(&figure.svg);
    }
    assert!(figures[2].svg.contains(&format!(
        "normalized {} (history range)",
        "<tspan font-style=\"italic\">x</tspan><tspan baseline-shift=\"-0.214em\" dx=\"0.081em\" font-size=\"70%\">3</tspan>"
    )));
    assert!(!figures[0].svg.contains("final minus current x2"));
    let logarithmic = design_variable_summaries_svg(
        &history,
        &DesignVariableSummaryPlotOptions {
            line_type: HistoryRenderer::SemilogX,
            ..DesignVariableSummaryPlotOptions::default()
        },
        &FigureOptions::default(),
    )
    .unwrap();
    assert!(logarithmic.iter().all(|figure| figure.skipped == 3));
}

/// Return the data-area height and vertical tick labels of each panel of a composed figure.
fn panel_heights_and_vertical_ticks(svg: &str) -> Vec<(String, Vec<String>)> {
    let marker = "text-anchor=\"end\">";
    svg.split("<svg x=\"")
        .skip(1)
        .map(|panel| {
            let rect = &panel[panel.find("-data\"><rect ").unwrap()..];
            let height = rect.split("height=\"").nth(1).unwrap();
            let ticks = panel
                .match_indices(marker)
                .map(|(start, _)| {
                    let text = &panel[start + marker.len()..];
                    text[..text.find('<').unwrap()].to_string()
                })
                .collect();
            (height[..height.find('"').unwrap()].to_string(), ticks)
        })
        .collect()
}

/// A summary title keeps one data height and tick set for the value and difference panels.
#[test]
fn summary_title_keeps_one_scale_for_value_and_difference_panels() {
    let designs = array![[8.0], [4.0], [1.0]];
    let figures = design_variable_summaries_svg(
        &DesignHistoryData {
            iterations: &[0.0, 1.0, 2.0],
            designs: designs.view(),
            lower_bounds: &[0.0],
            upper_bounds: &[10.0],
        },
        &DesignVariableSummaryPlotOptions::default(),
        &FigureOptions {
            height: 500,
            title: "Summary".into(),
            ..FigureOptions::default()
        },
    )
    .unwrap();
    let svg = &figures[0].svg;
    parse(svg);
    assert_eq!(svg.matches(">Summary</text>").count(), 1);
    let panels = panel_heights_and_vertical_ticks(svg);
    assert_eq!(panels.len(), 3);
    assert!(!panels[0].1.is_empty());
    assert_eq!(panels[0], panels[1]);
}

/// Draw the scalarized views of three designs with two objectives and the given recorded scalars.
fn scalarized(
    base: &Array2<f64>,
    scalars: &[f64],
) -> designopt_plotting::Result<designopt_plotting::SvgPlot> {
    scalarized_objectives_svg(
        &ScalarizedObjectiveData {
            iterations: &[0.0, 1.0, 3.0],
            base_objectives: base.view(),
            scalar_objectives: scalars,
        },
        &ScalarizedObjectivePlotOptions::default(),
        &FigureOptions::default(),
    )
}

/// Scalarized views count a `+inf` value and reject one column, NaN, and magnitudes above `1e307`.
#[test]
fn scalarized_views_count_unavailable_values_and_reject_one_column() {
    let base = array![[0.0, 1.0], [0.25, 0.25], [1.0, 0.0]];
    let scalars = [0.5, 0.25, 0.5];
    let complete = scalarized(&base, &scalars).unwrap();
    assert_eq!(complete.skipped, 0);
    assert!(complete.svg.contains("recorded scalar objective"));
    parse(&complete.svg);
    let mut masked = base.clone();
    masked[[1, 1]] = f64::INFINITY;
    let gap = scalarized(&masked, &scalars).unwrap();
    assert!(gap.skipped >= 1);
    assert!(gap.plotted < complete.plotted);
    parse(&gap.svg);
    let one = base.column(0).to_owned().insert_axis(ndarray::Axis(1));
    let mut nan = base.clone();
    nan[[0, 0]] = f64::NAN;
    let mut huge = base.clone();
    huge[[2, 0]] = 1.1e307;
    for rows in [one, nan, huge] {
        assert!(matches!(
            scalarized(&rows, &scalars),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    let mut limit = base.clone();
    limit[[2, 0]] = -1e307;
    assert!(scalarized(&limit, &scalars).is_ok());
}

/// Projection panels share one left margin and the key band, so all have one data width.
#[test]
fn projection_panels_keep_one_data_width_beside_the_shared_key() {
    // The ranges of f3 need tick labels of another width than those of f2.
    let base = array![[0.0, 0.0, 0.0], [0.25, 0.5, 0.125], [1.0, 1.0, 0.25]];
    let svg = scalarized(&base, &[0.5, 0.25, 0.5]).unwrap().svg;
    // Return `(width, height, has key)` of the data area of each nested panel.
    let areas: Vec<(String, String, bool)> = svg
        .split("<svg x=\"")
        .skip(1)
        .filter_map(|panel| {
            let rect = &panel[panel.find("-data\"><rect ")?..];
            let value = |name: &str| {
                let text = rect.split(&format!("{name}=\"")).nth(1).unwrap();
                text[..text.find('"').unwrap()].to_string()
            };
            Some((value("width"), value("height"), panel.contains("Gradient")))
        })
        .collect();
    let key = areas.iter().find(|area| area.2).unwrap();
    // The projection panels share the data height of the key panel.
    let projections: Vec<_> = areas.iter().filter(|area| area.1 == key.1).collect();
    assert_eq!(projections.len(), 3);
    assert!(
        projections.iter().all(|area| area.0 == key.0),
        "{projections:?}"
    );
}

/// The end labels of a continuous key have at least the decimals of its tick labels, so an end
/// does not look rounded (#34); an end beside whole ticks keeps its own decimals.
#[test]
fn scalarized_key_end_labels_keep_the_tick_decimals() {
    let base = array![[0.0, 1.0], [0.25, 0.25], [1.0, 0.0]];
    let padded = scalarized(&base, &[1.8, 1.62, 1.5]).unwrap().svg;
    // The key, without the tick labels of the scalar history that it stands beside.
    let padded = &padded[padded.find("<linearGradient").unwrap()..];
    for text in [">1.80</text>", ">1.50</text>", ">1.55</text>"] {
        assert!(padded.contains(text), "{text}");
    }
    assert!(!padded.contains(">1.8</text>"));
    let unpadded = scalarized(&base, &[7.5, 3.0, 1.0]).unwrap().svg;
    assert!(unpadded.contains(">7.5</text>") && unpadded.contains(">7</text>"));
}

/// A projection marks only designs with a finite recorded scalar and two available objectives.
#[test]
fn scalarized_projections_mark_only_designs_with_a_recorded_scalar() {
    let base = array![[0.0, 1.0], [0.25, 0.25], [1.0, 0.0]];
    let start_marker = "r=\"5.5\"";
    let unavailable = scalarized(&base, &[f64::INFINITY; 3]).unwrap();
    for text in [
        start_marker,
        ">start</text>",
        ">final design</text>",
        "recorded scalar objective",
    ] {
        assert!(!unavailable.svg.contains(text), "{text}");
    }
    parse(&unavailable.svg);
    let drawn = scalarized(&base, &[0.5, 0.25, 0.5]).unwrap();
    for text in [
        start_marker,
        ">start</text>",
        ">final design</text>",
        "recorded scalar objective",
    ] {
        assert!(drawn.svg.contains(text), "{text}");
    }
    // Two objectives give one projection and the scalar history, which draw three designs each.
    assert_eq!(drawn.plotted, unavailable.plotted + 6);
}

/// A projection counts the earlier records that the final marker covers on the page.
#[test]
fn scalarized_projection_counts_the_records_under_the_final_marker() {
    let spread = scalarized(
        &array![[0.0, 1.0], [0.25, 0.25], [1.0, 0.0]],
        &[0.5, 0.25, 0.5],
    );
    assert!(!spread.unwrap().svg.contains("earlier record"));
    let stacked = scalarized(
        &array![[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        &[0.5, 0.25, 0.5],
    );
    let svg = stacked.unwrap().svg;
    assert!(svg.contains(">final + 1 earlier record here</text>"));
    parse(&svg);
}

/// A large constant recorded scalar still gives every projection key a span of colors.
#[test]
fn scalarized_key_keeps_a_span_for_a_large_constant_scalar() {
    let base = array![[0.0, 1.0], [0.25, 0.25], [1.0, 0.0]];
    // 1e20 - 0.5 and 1e20 + 0.5 round to 1e20, so the 0.5 widening alone gives no span.
    let drawn = scalarized(&base, &[1e20; 3]).unwrap();
    parse(&drawn.svg);
    let keys: Vec<&str> = drawn.svg.split("<linearGradient").skip(1).collect();
    assert!(!keys.is_empty());
    for key in keys {
        let gradient = &key[..key.find("</linearGradient>").unwrap()];
        let colors: BTreeSet<&str> = gradient
            .split("stop-color=\"")
            .skip(1)
            .map(|stop| &stop[..stop.find('"').unwrap()])
            .collect();
        assert!(colors.len() > 1, "{colors:?}");
    }
}

/// A dashboard writes one count note: each record once, a surface design without a value as
/// omitted, and the grid values in their own clause.
#[test]
fn dashboard_writes_one_count_note_for_records_and_grid_values() {
    let iterations = [0.0, 1.0, 2.0];
    let designs = array![[0.8, 0.6], [0.4, 0.3], [0.1, 0.0]];
    let objective = [1.0, f64::NAN, 0.01];
    let (x, y) = ([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]);
    let mut field = quadratic(&x, &y);
    field[[0, 0]] = f64::INFINITY;
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &iterations,
            designs: designs.view(),
            objective_values: &objective,
            lower_bounds: &[-1.0, -1.0],
            upper_bounds: &[1.0, 1.0],
            feasible: None,
        },
        landscape: Some(LandscapeData {
            x: &x,
            y: &y,
            objective: Some(field.view()),
            inequality: Vec::new(),
            equality: Vec::new(),
        }),
        gradient: None,
    };
    let style = PointResultPlotOptions {
        show_surface_scatter: true,
        ..PointResultPlotOptions::default()
    };
    let svg = point_optimization_results_svg(&data, &style, &FigureOptions::default())
        .unwrap()
        .figure
        .svg;
    assert_eq!(svg.matches(" shown: ").count(), 2);
    assert!(svg.contains("records shown: 2;"));
    assert!(svg.contains("grid values shown: 8;"));
    parse(&svg);
}

/// Reversing the selected coordinates must reverse each projection and preserve the iteration gaps.
#[test]
fn matrix_replays_retained_designs_on_fixed_row_scales() {
    use designopt_plotting::{DesignHistoryData, design_matrix_svg};
    let designs = array![[0., 1., 0.], [1., 0., 1.], [2., 2., 2.]];
    let history = DesignHistoryData {
        iterations: &[0., 3., 7.],
        designs: designs.view(),
        lower_bounds: &[0.; 3],
        upper_bounds: &[2.; 3],
    };
    let draw = |columns: &[usize], k| {
        design_matrix_svg(&history, Some(columns), k, &FigureOptions::default())
    };
    let first = draw(&[1, 0], Some(0)).unwrap();
    let middle = draw(&[1, 0], Some(1)).unwrap();
    let last = draw(&[1, 0], None).unwrap();
    parse(&last.svg);
    assert_eq!(first.size().unwrap(), last.size().unwrap());
    assert_eq!(middle.plotted, 8);
    assert!(middle.svg.contains("through iteration 3"));
    let paths = |svg: &str| {
        svg.split("<polyline ")
            .skip(1)
            .map(|p| {
                p.split("points=\"")
                    .nth(1)
                    .unwrap()
                    .split('"')
                    .next()
                    .unwrap()
                    .trim()
                    .to_owned()
            })
            .collect::<Vec<_>>()
    };
    let lines = paths(&middle.svg);
    assert_eq!(lines.len(), 4);
    let values = |i: usize| {
        lines[i]
            .split_whitespace()
            .map(|point| {
                let (x, y) = point.split_once(',').unwrap();
                (x.parse::<f64>().unwrap(), y.parse::<f64>().unwrap())
            })
            .collect::<Vec<_>>()
    };
    for row in [0, 2] {
        assert_eq!(values(row)[1].1, values(row + 1)[1].1);
    }
    assert!(values(1)[0].0 < values(1)[1].0 && values(2)[0].0 > values(2)[1].0);
    for (short, long) in lines.iter().zip(paths(&last.svg)) {
        assert!(long.starts_with(short));
    }
    assert_eq!(draw(&[0, 1, 2], None).unwrap().plotted, 27);
    assert!(draw(&[1, 1], None).is_err());
    assert!(draw(&[3], None).is_err());
    assert!(draw(&[0], Some(3)).is_err());
}
