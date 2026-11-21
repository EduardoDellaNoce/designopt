//! Protects the panels, validation, and counts of the point-result views.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    ContourLevels, DesignOptError, LandscapeData, ParetoArchiveData, ParetoArchivePlotOptions,
    PlotOptions, PointHistoryData, PointResultData, PointResultPlotOptions, ResultPanel,
    pareto_archive_svg, point_optimization_results_svg,
};
use ndarray::{Array2, array};

/// Parse an SVG document completely and fail on malformed XML.
fn parse(svg: &str) {
    let mut reader = quick_xml::Reader::from_str(svg);
    loop {
        if reader.read_event().unwrap() == quick_xml::events::Event::Eof {
            break;
        }
    }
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

/// Inconsistent histories and a missing or misplaced landscape are input errors.
///
/// Fixtures: an objective slice of another length; iterations that do not increase; a two-variable
/// result with `show_contour` and no landscape; a landscape for a three-variable result.
/// Regression: silent drawing of inconsistent evidence.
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
            &PlotOptions::default(),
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

/// A positive objective history that spans more than two decades keeps a linear axis and says
/// that late progress looks compressed; a narrow history has no such note.
///
/// Fixture: the three-variable history with objective values `[1000, 10, 1]`, then `[3, 2, 1]`.
/// Regression: a linear axis that hides compressed late progress without saying so.
#[test]
fn wide_positive_objective_history_gets_the_linear_axis_note() {
    let designs = array![[0.8, 0.6, 0.1], [0.4, 0.3, 0.2], [0.1, 0.0, 0.3]];
    let note = "positive values span more than two decades; a linear axis compresses late progress";
    for (values, expected) in [([1000.0, 10.0, 1.0], true), ([3.0, 2.0, 1.0], false)] {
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
        // A long note wraps at its "; " separator, so each part is checked on its own.
        let shown = note
            .split("; ")
            .all(|part| result.figure.svg.contains(part));
        assert_eq!(shown, expected, "objective values {values:?}");
    }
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
/// markers in the design panel) and `skipped == 1` (the NaN row).
/// Regression: a ringed archive member, or an invalid member drawn or not counted.
#[test]
fn pareto_archive_counts_archive_rows_and_skips_invalid_members() {
    let (designs, objectives, population) = pareto_fixture();
    let plot = pareto_archive_svg(
        &ParetoArchiveData {
            pareto_designs: designs.view(),
            pareto_objectives: objectives.view(),
            final_population_objectives: Some(population.view()),
            lower_bounds: &[0.0, 0.0],
            upper_bounds: &[1.0, 1.0],
        },
        &ParetoArchivePlotOptions::default(),
        &PlotOptions::default(),
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (5, 1));
    assert!(plot.svg.contains("final member not in the archive"));
    parse(&plot.svg);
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
