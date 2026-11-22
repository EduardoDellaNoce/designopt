//! Behavior tests of the region-state evolution renderers: legend keys, one-coordinate rows, and
//! the split between the SVG and the scene function.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_plotting::style::{BAD_COLOR, GOOD_COLOR};
use designopt_plotting::{
    Camera3d, CandidatePlotOptions, CandidateSliceData, DesignOptError, EvolutionLegend,
    EvolutionPanel, EvolutionRegion, EvolutionSampleClass, PlotOptions, RegionState, RegionStyle,
    SsoPhase, candidate_slice, component_evolution_scene, component_evolution_svg, scene3d_svg,
};
use ndarray::{Array2, ArrayView2, array};

/// Return the slice of the box `[low, high]^d` inside the unit design space, classified on a
/// coarse grid (step 0.05) by an exact box membership with a signed score.
fn box_slice(d: usize, low: f64, high: f64) -> CandidateSliceData {
    let unit = DesignBox::new(ndarray::Array1::zeros(d), ndarray::Array1::ones(d)).unwrap();
    let mut classifier = |rows: ArrayView2<'_, f64>| {
        let scores: Vec<f64> = rows
            .rows()
            .into_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| (low - v).max(v - high))
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect();
        Ok((scores.iter().map(|s| *s <= 0.0).collect(), scores))
    };
    let dimensions: Vec<usize> = (0..d).collect();
    candidate_slice(
        &unit,
        &unit,
        &dimensions,
        &vec![0.5; d],
        &mut classifier,
        &CandidatePlotOptions {
            step_size: Some(0.05),
            ..CandidatePlotOptions::default()
        },
    )
    .unwrap()
}

/// Return a panel of `d` coordinates with the three states (initial `[0.2, 0.6]`, grown
/// `[0.1, 0.8]`, trimmed `[0.2, 0.7]` per coordinate) and four samples of the classes acceptable,
/// outside trimmed, excluded by another component, and inside every trimmed region.
fn panel(d: usize) -> EvolutionPanel {
    let regions = vec![
        EvolutionRegion {
            state: RegionState::Initial,
            slice: box_slice(d, 0.2, 0.6),
            style: RegionStyle::initial(),
        },
        EvolutionRegion {
            state: RegionState::Grown,
            slice: box_slice(d, 0.1, 0.8),
            style: RegionStyle::grown(),
        },
        EvolutionRegion {
            state: RegionState::Trimmed,
            slice: box_slice(d, 0.2, 0.7),
            style: RegionStyle::trimmed(),
        },
    ];
    let columns = array![[0.4], [0.9], [0.3], [0.5]];
    let points = Array2::from_shape_fn((4, d), |(r, _)| columns[[r, 0]]);
    EvolutionPanel {
        title: "component 1, iteration k = 2, exploration".into(),
        axis_labels: (1..=d).map(|j| format!("x_{j}")).collect(),
        limits: vec![[0.0, 1.0]; d],
        regions,
        sample_points: points,
        sample_classes: vec![
            EvolutionSampleClass::Acceptable,
            EvolutionSampleClass::OutsideTrimmed,
            EvolutionSampleClass::ExcludedByOtherComponent,
            EvolutionSampleClass::InsideEveryTrimmed,
        ],
        sample_colors: vec![GOOD_COLOR, BAD_COLOR, BAD_COLOR, BAD_COLOR],
        point_size: 8.0,
        phase: SsoPhase::Exploration,
        first_iteration: false,
    }
}

/// Return a shown legend with a title.
fn legend() -> EvolutionLegend {
    EvolutionLegend {
        show: true,
        title: "acceptable (the label that drives trimming): meets every performance requirement"
            .into(),
        states: None,
        classes: None,
    }
}

/// A two-coordinate panel names its three region states and its four sample classes. The keys of
/// the grown region and of the samples excluded by another component take two lines each, as
/// DesignOptPy breaks them. Fixture: [`panel`] with two coordinates.
///
/// Regression: a state or class without a key.
#[test]
fn two_coordinate_panel_names_its_states_and_classes() {
    let plot = component_evolution_svg(
        &panel(2),
        &legend(),
        &PlotOptions {
            width: 660,
            height: 660,
            ..PlotOptions::default()
        },
    )
    .unwrap();
    for line in [
        "region at the start",
        "region after growth",
        "(before trimming)",
        "region after trimming",
        "acceptable sample",
        "not acceptable, outside the trimmed region",
        "not acceptable, inside the trimmed region,",
        "excluded by another component",
        "not acceptable, inside every trimmed region",
    ] {
        assert!(
            plot.svg.contains(&format!(">{line}</text>")),
            "legend lacks the line {line}"
        );
    }
    assert_eq!(plot.plotted, 4);
}

/// Return the width and height of the clip rectangle of the first panel of an SVG figure: the
/// data area.
fn data_area(svg: &str) -> (f64, f64) {
    let rect = svg
        .split("<clipPath id=\"panel-0\"><rect ")
        .nth(1)
        .and_then(|rest| rest.split("/>").next())
        .unwrap();
    let value = |name: &str| -> f64 {
        rect.split(&format!("{name}=\""))
            .nth(1)
            .and_then(|rest| rest.split('"').next())
            .unwrap()
            .parse()
            .unwrap()
    };
    (value("width"), value("height"))
}

/// A two-coordinate panel has a square data area over equal design-space ranges, also when the
/// figure leaves a wider place for it. Fixture: [`panel`] with two coordinates in a 660 x 660
/// figure with a legend.
///
/// Regression: the data area filled its rectangular place, which stretched the region shapes.
#[test]
fn two_coordinate_panel_keeps_a_square_data_area() {
    let plot = component_evolution_svg(
        &panel(2),
        &legend(),
        &PlotOptions {
            width: 660,
            height: 660,
            ..PlotOptions::default()
        },
    )
    .unwrap();
    let (width, height) = data_area(&plot.svg);
    assert!((width - height).abs() < 0.01, "{width} x {height}");
}

/// The scene of three coordinates spans the design-space ranges of the panel, not only its
/// geometry, so successive iterations share one frame. Fixture: [`panel`] with three coordinates
/// (geometry within `[0.1, 0.9]`) and the limits `[0, 1]` or `[-100, 100]` per coordinate.
///
/// Regression: the scene ignored the limits, so both limits gave the same figure.
#[test]
fn three_coordinate_scene_spans_the_design_space() {
    let render = |limits: [f64; 2]| {
        let three = EvolutionPanel {
            limits: vec![limits; 3],
            ..panel(3)
        };
        let scene = component_evolution_scene(&three, &legend()).unwrap();
        assert_eq!(scene.axis_limits, Some([limits; 3]));
        scene3d_svg(&scene, &Camera3d::default(), &PlotOptions::default())
            .unwrap()
            .svg
    };
    let unit = render([0.0, 1.0]);
    let wide = render([-100.0, 100.0]);
    assert_ne!(unit, wide);
    assert!(wide.contains(">100<"), "the box axes lack the tick 100");
}

/// The scene of three coordinates carries the panel title, and the scene renderer writes it as the
/// plot title. A plot title in the options as well is an input error, because a figure has one
/// title line. Fixture: [`panel`] with three coordinates.
///
/// Regression: the scene function validated the panel title, but no output showed it.
#[test]
fn three_coordinate_scene_writes_the_panel_title() {
    let scene = component_evolution_scene(&panel(3), &legend()).unwrap();
    let plot = scene3d_svg(&scene, &Camera3d::default(), &PlotOptions::default()).unwrap();
    assert!(
        plot.svg
            .contains(">component 1, iteration k = 2, exploration</text>"),
        "the scene lacks the panel title"
    );
    let both = PlotOptions {
        title: "figure".into(),
        ..PlotOptions::default()
    };
    let error = scene3d_svg(&scene, &Camera3d::default(), &both).unwrap_err();
    assert!(
        matches!(&error, DesignOptError::InvalidInput(message) if message.ends_with("not both")),
        "{error}"
    );
}

/// A one-coordinate panel draws one row per state and per sample group, each named on the
/// vertical axis. Its shown legend lists the sample classes and no region key, because the rows
/// name the region states. Fixture: [`panel`] with one coordinate and the shown [`legend`].
///
/// Regression: overlapping intervals and samples; and P20-R3-02, a one-coordinate legend that
/// listed the region keys "region after growth", "region before trimming", and "region after
/// trimming" next to the rows that already name these states.
#[test]
fn one_coordinate_panel_draws_state_and_sample_rows() {
    let plot = component_evolution_svg(
        &panel(1),
        &legend(),
        &PlotOptions {
            width: 780,
            height: 490,
            ..PlotOptions::default()
        },
    )
    .unwrap();
    for text in [
        "not acceptable, inside the trimmed region (n = 2)",
        "not acceptable, outside the trimmed region (n = 1)",
        "acceptable (n = 1)",
        "after trimming",
        "after growth, before trimming",
        "at the start",
    ] {
        assert!(plot.svg.contains(text), "rows lack {text}");
    }
    for class in [
        ">acceptable sample</text>",
        ">not acceptable, outside the trimmed region</text>",
    ] {
        assert!(plot.svg.contains(class), "legend lacks {class}");
    }
    // The row names have no "region" prefix, so these texts can only be legend keys.
    for key in [
        "region after trimming",
        "region before trimming",
        "region after growth",
    ] {
        assert!(!plot.svg.contains(key), "legend lists the region key {key}");
    }
}

/// A series legend names the region before trimming with one key, "region before trimming", when
/// it lists the grown state of exploration and the before-trim state of consolidation. Fixture:
/// [`panel`] with two coordinates and a shown series legend of the states initial, grown, before
/// trim, and trimmed.
///
/// Regression: P20-R3-01, a series legend with the two keys "region after growth\n(before
/// trimming)" and "region before trimming" for one region.
#[test]
fn series_legend_names_the_region_before_trimming_once() {
    let series = EvolutionLegend {
        states: Some(vec![
            RegionState::Initial,
            RegionState::Grown,
            RegionState::BeforeTrim,
            RegionState::Trimmed,
        ]),
        ..legend()
    };
    let plot = component_evolution_svg(
        &panel(2),
        &series,
        &PlotOptions {
            width: 660,
            height: 660,
            ..PlotOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        plot.svg.matches(">region before trimming</text>").count(),
        1
    );
    assert!(!plot.svg.contains("region after growth"));
    assert!(!plot.svg.contains("(before trimming)"));
    for key in [
        ">region at the start</text>",
        ">region after trimming</text>",
    ] {
        assert!(plot.svg.contains(key), "legend lacks {key}");
    }
}

/// Three coordinates belong to the scene function, which draws the grown and trimmed surfaces in
/// their fills; the SVG function rejects them. Fixture: [`panel`] with three coordinates.
///
/// Regression: a flattened 3D region.
#[test]
fn three_coordinate_input_needs_the_scene_function() {
    let three = panel(3);
    let error = component_evolution_svg(&three, &legend(), &PlotOptions::default()).unwrap_err();
    assert!(
        matches!(&error, DesignOptError::InvalidInput(message) if message == "use component_evolution_scene for three coordinates"),
        "{error}"
    );
    let scene = component_evolution_scene(&three, &legend()).unwrap();
    assert!(!scene.triangles.is_empty());
    assert!(scene.triangles.iter().any(|t| t.opacity == 0.2));
    assert!(scene.triangles.iter().any(|t| t.opacity == 0.32));
    assert_eq!(scene.points.len(), 4);
}

/// The region-evolution view draws linear axes only, so a symmetric logarithmic scale in
/// `PlotOptions` is an input error, as in every plot that does not honor the scales. Fixture:
/// [`panel`] with two coordinates and `x_scale = AxisScale::SymmetricLog`.
///
/// Regression: the figure ignores a requested scale silently.
#[test]
fn evolution_view_rejects_a_scale_that_is_not_linear() {
    let options = PlotOptions {
        x_scale: designopt_plotting::AxisScale::SymmetricLog {
            linear_threshold: 0.1,
        },
        ..PlotOptions::default()
    };
    let error = component_evolution_svg(&panel(2), &legend(), &options).unwrap_err();
    assert!(
        matches!(&error, DesignOptError::InvalidInput(message) if message.contains("linear axes only")),
        "{error}"
    );
}
