//! Protects the panels, validation, and counts of the point-result views.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    AxisScale, ContourLevels, DesignHistoryData, DesignOptError, DesignVariableSummaryPlotOptions,
    HistoryRenderer, LandscapeData, ParetoArchiveData, ParetoArchivePlotOptions, PlotOptions,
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

/// Return the texts of the horizontal tick labels of an SVG figure: the centered text elements
/// without their own font size (titles, notes, and axis labels set one).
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

/// A two-variable dashboard draws the two history panels, the contour, and the surface, and the
/// two optional panel groups in DesignOptPy order. The contour key names quantile levels only when
/// the quantile rule set them.
///
/// Fixture: a 3-row history on `[-1, 1]^2` and a 3-by-3 landscape of `x^2 + y^2`; then both
/// `make_*` flags; then explicit contour levels.
/// Regression: a panel that disappears or changes order, or a key that claims quantile levels that
/// were not used.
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
    let style = PointResultPlotOptions::default();
    let result = point_optimization_results_svg(&data, &style, &PlotOptions::default()).unwrap();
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

    let all = PointResultPlotOptions {
        make_individual_design_variable_plots: true,
        make_normalized_design_variable_plots: true,
        ..PointResultPlotOptions::default()
    };
    let result = point_optimization_results_svg(&data, &all, &PlotOptions::default()).unwrap();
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
            ResultPanel::Contour,
            ResultPanel::Surface
        ]
    );
    parse(&result.figure.svg);

    let explicit = PointResultPlotOptions {
        contour_levels: ContourLevels::Values(vec![0.5, 1.5]),
        ..PointResultPlotOptions::default()
    };
    let result = point_optimization_results_svg(&data, &explicit, &PlotOptions::default()).unwrap();
    assert!(!result.figure.svg.contains("quantiles"));
}

/// A three-variable dashboard has the two history panels only.
///
/// Fixture: 3 rows and 3 design columns, no landscape.
/// Regression: spatial panels for a result with other than two design variables.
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
    let result = point_optimization_results_svg(
        &data,
        &PointResultPlotOptions::default(),
        &PlotOptions::default(),
    )
    .unwrap();
    assert_eq!(
        result.panels,
        [ResultPanel::DesignHistory, ResultPanel::ObjectiveHistory]
    );
    parse(&result.figure.svg);
}

/// Inconsistent histories, a missing or misplaced landscape, and a caller axis scale are input
/// errors.
///
/// Fixtures: an objective slice of another length; iterations that do not increase; a two-variable
/// result with `show_contour` and no landscape; a landscape for a three-variable result; a valid
/// two-variable result with `PlotOptions::y_scale` set to `AxisScale::Log`.
/// Regression: silent drawing of inconsistent evidence, or a caller scale that no panel honors.
#[test]
fn dashboard_rejects_inconsistent_history_and_missing_landscape() {
    let two = array![[0.8, 0.6], [0.4, 0.3], [0.1, 0.0]];
    let three = array![[0.8, 0.6, 0.1], [0.4, 0.3, 0.2], [0.1, 0.0, 0.3]];
    let (x, y) = ([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]);
    let field = quadratic(&x, &y);
    let draw_with = |designs: &Array2<f64>,
                     iterations: &[f64],
                     objective: &[f64],
                     with_grid: bool,
                     plot: &PlotOptions| {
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
        point_optimization_results_svg(&data, &PointResultPlotOptions::default(), plot)
    };
    let draw = |designs: &Array2<f64>, iterations: &[f64], objective: &[f64], with_grid: bool| {
        draw_with(
            designs,
            iterations,
            objective,
            with_grid,
            &PlotOptions::default(),
        )
    };
    let logarithmic = PlotOptions {
        y_scale: AxisScale::Log,
        ..PlotOptions::default()
    };
    let results = [
        draw(&two, &[0.0, 1.0, 2.0], &[1.0, 0.5], true),
        draw(&two, &[0.0, 2.0, 2.0], &[1.0, 0.5, 0.2], true),
        draw(&two, &[0.0, 1.0, 2.0], &[1.0, 0.5, 0.2], false),
        draw(&three, &[0.0, 1.0, 2.0], &[1.0, 0.5, 0.2], true),
        draw_with(&two, &[0.0, 1.0, 2.0], &[1.0, 0.5, 0.2], true, &logarithmic),
    ];
    for result in results {
        assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    }
    assert!(draw(&two, &[0.0, 1.0, 2.0], &[1.0, 0.5, 0.2], true).is_ok());
}

/// A missing objective value is skipped and counted, not drawn as a value.
///
/// Fixture: the three-variable history with one NaN objective value.
/// Regression: NaN drawn as zero or joined across the gap.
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
        &PlotOptions::default(),
    )
    .unwrap();
    assert!(result.figure.skipped >= 1);
    assert!(result.figure.svg.contains("value unavailable (1)"));
    parse(&result.figure.svg);
}

/// Tick-label markup of a logarithmic axis decade `10^k`, as the frame writes it.
const DECADE_LABEL: &str = ">10<tspan baseline-shift=\"super\"";

/// A positive objective history that spans more than two decades gets a logarithmic objective
/// axis and no linear-axis note; a narrow history keeps a linear axis.
///
/// Fixture: the three-variable history with objective values `[1000, 10, 1]`, then `[3, 2, 1]`,
/// with the default `line` renderer. The observable of the logarithmic axis is its decade tick
/// labels `10^k`; the other panel (the design history) has a linear axis without them.
/// Regression: a lost logarithmic switch, or the 2a note left after the switch.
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
            &PlotOptions::default(),
        )
        .unwrap();
        let svg = &result.figure.svg;
        assert_eq!(
            svg.contains(DECADE_LABEL),
            logarithmic,
            "objective values {values:?}"
        );
        assert!(!svg.contains("a linear axis compresses late progress"));
        parse(svg);
    }
}

/// The stem and logarithmic renderers draw every panel of a full dashboard on valid data.
///
/// Fixture: the two-variable history and landscape of
/// `two_variable_dashboard_draws_history_contour_and_surface_panels` with both `make_*` flags,
/// so the normalized, individual, and difference panels draw with each renderer; then the
/// renderers `stem` and `semilogy`. Expect the panels of the `line` renderer. With `semilogy`, the
/// fixed ranges `[0, 1.05]` and the display limits `[-1, 1]` have no position on the logarithmic
/// value axis, and the panels take their automatic logarithmic ranges instead.
/// Regression: a renderer that drops a panel, or an input error from a fixed range that a
/// logarithmic axis cannot place.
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
        point_optimization_results_svg(&data, &style, &PlotOptions::default()).unwrap()
    };
    let expected = draw(HistoryRenderer::Line).panels;
    for renderer in [HistoryRenderer::Stem, HistoryRenderer::SemilogY] {
        let result = draw(renderer);
        assert_eq!(result.panels, expected, "{}", renderer.as_str());
        parse(&result.figure.svg);
    }
}

/// A logarithmic iteration axis omits the initial row, which has iteration 0, and counts it.
///
/// Fixture: the three-variable history of `three_variable_dashboard_has_no_spatial_panels`
/// (panels `[DesignHistory, ObjectiveHistory]`, positive objective values) with `semilogx`.
/// Expect `skipped` larger by 4 than with `line`: the initial row of the three design series and
/// of the objective series. The count note names the omission.
/// Regression: a false start height at the left edge, or an omission without a count.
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
            ..PointResultPlotOptions::default()
        };
        point_optimization_results_svg(&data, &style, &PlotOptions::default()).unwrap()
    };
    let (line, logarithmic) = (draw(HistoryRenderer::Line), draw(HistoryRenderer::SemilogX));
    assert_eq!(
        logarithmic.panels,
        [ResultPanel::DesignHistory, ResultPanel::ObjectiveHistory]
    );
    assert_eq!(logarithmic.figure.skipped, line.figure.skipped + 4);
    assert_eq!(logarithmic.figure.plotted + 4, line.figure.plotted);
    assert!(
        logarithmic
            .figure
            .svg
            .contains("omitted as nonpositive on a log axis: 3")
    );
    parse(&logarithmic.figure.svg);
}

/// Return the Pareto fixture: two archive members and a population with one archive member, one
/// other member, and one invalid member.
fn pareto_fixture() -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    (
        array![[0.75, 0.1], [0.25, 0.2]],
        array![[0.75, 0.25], [0.25, 0.75]],
        array![[0.0, 1.0], [0.25, 0.75], [f64::NAN, f64::NAN]],
    )
}

/// The Pareto view counts its markers and skips invalid population members; a population member
/// equal to an archive row gets no ring.
///
/// Fixture: two design columns, bounds `[0, 1]^2`, the archive and population of `pareto_fixture`.
/// Expect `plotted == 5` (two archive markers and one ring in the objective panel, two archive
/// markers in the design panel) and `skipped == 1` (the NaN row). With `semilogx`, the ring at
/// `f1 = 0` has no position on the logarithmic first-objective axis: `plotted == 4`,
/// `skipped == 2`, and no ring legend entry.
/// Regression: a ringed archive member, an invalid member drawn or not counted, or a mark drawn at
/// a false position on a logarithmic axis.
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
        &PlotOptions::default(),
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (5, 1));
    assert!(plot.svg.contains("final member not in the archive"));
    parse(&plot.svg);
    let logarithmic = pareto_archive_svg(
        &data,
        &ParetoArchivePlotOptions {
            line_type: HistoryRenderer::SemilogX,
            ..ParetoArchivePlotOptions::default()
        },
        &PlotOptions::default(),
    )
    .unwrap();
    assert_eq!((logarithmic.plotted, logarithmic.skipped), (4, 2));
    assert!(!logarithmic.svg.contains("final member not in the archive"));
    assert!(
        logarithmic
            .svg
            .contains("omitted as nonpositive on a log axis: 1")
    );
    parse(&logarithmic.svg);
}

/// The Pareto view rejects one objective column, and an infinite bound of a displayed design
/// coordinate when the bounds set the design axes.
///
/// Fixtures: the archive with only its first objective column; the fixture of
/// `pareto_archive_counts_archive_rows_and_skips_invalid_members` with an infinite upper bound of
/// design coordinate 0 and `use_design_space_as_axis_limits` true (error) and false (drawn).
/// Regression: a one-objective "multiobjective" view, or a design axis built from an infinite bound.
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
        &PlotOptions::default(),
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
    let rejected = pareto_archive_svg(&data, &bounded, &PlotOptions::default());
    assert!(matches!(
        rejected,
        Err(DesignOptError::InvalidInput(message))
            if message == "use_design_space_as_axis_limits needs finite bounds of the displayed design coordinates"
    ));
    let fitted = pareto_archive_svg(
        &data,
        &ParetoArchivePlotOptions::default(),
        &PlotOptions::default(),
    );
    assert!(fitted.is_ok());
}

/// The visibility switches hide supplied data instead of rejecting it, as in DesignOptPy.
///
/// Fixtures: the 3-row history on `[-1, 1]^2` and the 3-by-3 landscape of `x^2 + y^2` with one
/// inequality residual `x - 0.25`; the archive and population of `pareto_fixture`.
/// Expect: `show_constraints: false` draws the contour and surface without the boundary and the
/// infeasible region; `show_contour` and `show_surface` false draw a contour panel of the boundary
/// alone, without the objective key; `show_population: false` gives `plotted == 4` (the archive
/// markers of both panels), `skipped == 0`, and no ring.
/// Regression: a visibility switch that rejects existing data, or hidden data that is drawn or
/// counted.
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
        ..PointResultPlotOptions::default()
    };
    let result =
        point_optimization_results_svg(&data, &hidden_constraints, &PlotOptions::default())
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
        show_surface: false,
        ..PointResultPlotOptions::default()
    };
    let result =
        point_optimization_results_svg(&data, &constraints_only, &PlotOptions::default()).unwrap();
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
        &PlotOptions::default(),
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (4, 0));
    assert!(!plot.svg.contains("final member not in the archive"));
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

/// The pairwise projection panels follow the selected pairs in the given order, or every pair
/// `[i, j]` with `i < j`; their designs are colored by the recorded scalar with a key. A selection
/// without the switch, an empty or invalid selection, and the switch with one variable are input
/// errors.
///
/// Fixture: the three-variable history with `pairwise_projections` and `selected_pairs`
/// `[[0, 2]]`; then without a selection; then the invalid requests.
/// Regression: wrong projection columns, a lost or added pair, or a silent invalid selection.
#[test]
fn pairwise_panels_follow_selected_pairs() {
    let designs = array![[0.8, 0.6, 0.1], [0.4, 0.3, 0.2], [0.1, 0.0, 0.3]];
    let data = three_variable_history(&designs);
    let draw = |switch: bool, pairs: Option<Vec<[usize; 2]>>| {
        let style = PointResultPlotOptions {
            pairwise_projections: switch,
            selected_pairs: pairs,
            ..PointResultPlotOptions::default()
        };
        point_optimization_results_svg(&data, &style, &PlotOptions::default())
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
    let style = PointResultPlotOptions {
        pairwise_projections: true,
        ..PointResultPlotOptions::default()
    };
    assert!(matches!(
        point_optimization_results_svg(&one_variable, &style, &PlotOptions::default()),
        Err(DesignOptError::InvalidInput(message))
            if message == "pairwise projections require at least two design variables"
    ));
}

/// A history tick cap labels retained iteration numbers only, keeps both ends, and leaves out a
/// tick at 0 on a logarithmic iteration axis; a cap below two is an input error in the dashboard
/// and in the per-variable figures.
///
/// Fixture: a one-variable history at the sparse iterations `[0, 1, 3, 6]` with
/// `maximum_history_ticks` 3 (ticks `0, 3, 6`), then with `semilogx` (ticks `3, 6`), then caps 1
/// and 0. The horizontal tick labels of both history panels are compared exactly.
/// Regression: invented iteration labels, a lost endpoint, a tick at a position the axis cannot
/// show, or a cap that cannot select two ends.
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
        point_optimization_results_svg(&data, &style, &PlotOptions::default())
    };
    let labels = |names: &[&str]| names.iter().map(|s| s.to_string()).collect::<BTreeSet<_>>();
    let capped = draw(3, HistoryRenderer::Line).unwrap();
    assert_eq!(
        horizontal_tick_labels(&capped.figure.svg),
        labels(&["0", "3", "6"])
    );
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
            &PlotOptions::default(),
        );
        assert!(matches!(summaries, Err(DesignOptError::InvalidInput(_))));
    }
}

/// The per-variable summaries return one composed three-panel figure per design variable, in
/// variable order, with the value, difference, and normalized panels of that variable.
///
/// Fixture: the three-variable designs of `three_variable_dashboard_has_no_spatial_panels` (the
/// third variable unbounded). Expect three figures; each draws its 3 records in each of its 3
/// panels (`plotted == 9`); figure `k` names variable `k` in its difference panel; the unbounded
/// variable is normalized by its history range. With `semilogx`, each panel omits and counts the
/// initial row (`skipped == 3`).
/// Regression: a merged figure, a lost per-variable panel, or a panel of another variable.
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
        &PlotOptions::default(),
    )
    .unwrap();
    assert_eq!(figures.len(), 3);
    for (k, figure) in figures.iter().enumerate() {
        assert_eq!((figure.plotted, figure.skipped), (9, 0), "figure {k}");
        assert!(
            figure
                .svg
                .contains(&format!("final minus current x{}", k + 1))
        );
        parse(&figure.svg);
    }
    assert!(figures[2].svg.contains("normalized x3 (history range)"));
    assert!(!figures[0].svg.contains("final minus current x2"));
    let logarithmic = design_variable_summaries_svg(
        &history,
        &DesignVariableSummaryPlotOptions {
            line_type: HistoryRenderer::SemilogX,
            ..DesignVariableSummaryPlotOptions::default()
        },
        &PlotOptions::default(),
    )
    .unwrap();
    assert!(logarithmic.iter().all(|figure| figure.skipped == 3));
}

/// Return the data-area height and the vertical tick labels of each panel of a composed figure:
/// the height of the clip rectangle of the data area, and the texts of the right-aligned text
/// elements without their own fill (color-key labels set one).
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

/// A title on the per-variable summary keeps one data height, screen scale, and vertical tick
/// set for the value and the difference panels.
///
/// Fixture: one variable with designs `[8, 4, 1]` at iterations `[0, 1, 2]`, bounds `[0, 10]`, a
/// 500-pixel panel height, and the title "Summary". Expect the title once, and equal data-area
/// heights and equal vertical tick labels in the value and the difference panel.
/// Regression: the title band of the first panel shrinks only the value panel, so the two panels
/// that share one range get different screen scales and tick sets.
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
        &PlotOptions {
            height: 500,
            title: "Summary".into(),
            ..PlotOptions::default()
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

/// Draw the scalarized views of three recorded designs with two objective columns and the given
/// recorded scalars, with the default options.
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
        &PlotOptions::default(),
    )
}

/// The scalarized views skip and count an unavailable (`+inf`) objective value, and reject one
/// objective column, a NaN, and a finite magnitude above `1e307`.
///
/// Fixture: the DesignOptPy test rows `f1 = [0, 0.25, 1]`, `f2 = [1, 0.25, 0]` at iterations
/// `[0, 1, 3]` with recorded scalars `0.5 (f1 + f2)`; then `f2` of row 1 set to `+inf`; then one
/// column, a NaN, `1.1e307` (rejected), and `1e307` (drawn).
/// Regression: a masked value drawn or not counted, a silent one-objective view, or a difference
/// that overflows.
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

/// A projection draws a design, its start marker, and its final marker only with a finite
/// recorded scalar and two available objective values; without any finite scalar it draws no
/// marker, no end marker, no legend entry for them, and no color key.
///
/// Fixture: the rows of `scalarized_views_count_unavailable_values_and_reject_one_column` with
/// every recorded scalar `+inf`, then with finite scalars (the markers, the end-marker legend
/// entries, and the key appear).
/// Regression: end markers at designs that the projection does not draw, or a key without colored
/// designs.
#[test]
fn scalarized_projections_mark_only_designs_with_a_recorded_scalar() {
    let base = array![[0.0, 1.0], [0.25, 0.25], [1.0, 0.0]];
    let start_marker = "r=\"5.5\"";
    let unavailable = scalarized(&base, &[f64::INFINITY; 3]).unwrap();
    for text in [
        start_marker,
        ">start</text>",
        ">final</text>",
        "recorded scalar objective",
    ] {
        assert!(!unavailable.svg.contains(text), "{text}");
    }
    parse(&unavailable.svg);
    let drawn = scalarized(&base, &[0.5, 0.25, 0.5]).unwrap();
    for text in [
        start_marker,
        ">start</text>",
        ">final</text>",
        "recorded scalar objective",
    ] {
        assert!(drawn.svg.contains(text), "{text}");
    }
    // The two projections draw three colored designs each.
    assert_eq!(drawn.plotted, unavailable.plotted + 6);
}

/// A constant recorded scalar too large for the 0.5 widening still gives every projection key a
/// span: more than one gradient color.
///
/// Fixture: the rows of `scalarized_views_count_unavailable_values_and_reject_one_column` with
/// every recorded scalar `1e20`, where `1e20 - 0.5` and `1e20 + 0.5` round to `1e20`. Expect each
/// color-key gradient to hold at least two stop colors.
/// Regression: a collapsed key range, which paints every stop in one color and stacks the two end
/// labels.
#[test]
fn scalarized_key_keeps_a_span_for_a_large_constant_scalar() {
    let base = array![[0.0, 1.0], [0.25, 0.25], [1.0, 0.0]];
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
