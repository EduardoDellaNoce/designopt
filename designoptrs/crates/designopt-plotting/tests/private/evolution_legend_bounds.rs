//! Private tests of the evolution legends: every legend line stays inside its figure at the sizes
//! that the component-evolution adapter uses, measured with the text width estimate of the crate.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    EvolutionLegend, EvolutionPanel, EvolutionRegion, EvolutionSampleClass, RegionState,
    RegionStyle, component_evolution_scene, component_evolution_svg,
};
use crate::candidate::CandidateSliceData;
use crate::frame::text_width;
use crate::style::{BAD_COLOR, GOOD_COLOR};
use crate::{Camera3d, PlotOptions, SsoPhase, scene3d_svg};
use ndarray::Array2;

/// The longest acceptability rule of a legend title (the rule of requirement space Omega3).
const RULE: &str = "acceptable (the label that drives trimming): meets every performance requirement, or is infeasible";

/// Return a panel of `d` coordinates in `phase` with the region states `states` and one sample of
/// each class. The slices are empty, so a single figure merges the keys of its equal drawings and
/// writes the longest region keys.
fn panel(d: usize, phase: SsoPhase, states: &[RegionState]) -> EvolutionPanel {
    let slice = CandidateSliceData {
        dimensions: (0..d).collect(),
        ..CandidateSliceData::default()
    };
    let regions = states
        .iter()
        .map(|&state| EvolutionRegion {
            state,
            slice: slice.clone(),
            style: match state {
                RegionState::Initial => RegionStyle::initial(),
                RegionState::Grown | RegionState::BeforeTrim => RegionStyle::grown(),
                RegionState::Trimmed => RegionStyle::trimmed(),
            },
        })
        .collect();
    let classes = EvolutionSampleClass::ALL.to_vec();
    EvolutionPanel {
        title: "iteration k = 2, exploration".into(),
        axis_labels: (1..=d).map(|j| format!("x_{j}")).collect(),
        limits: vec![[0.0, 1.0]; d],
        regions,
        sample_points: Array2::from_elem((classes.len(), d), 0.5),
        sample_colors: classes
            .iter()
            .map(|&class| {
                if class == EvolutionSampleClass::Acceptable {
                    GOOD_COLOR
                } else {
                    BAD_COLOR
                }
            })
            .collect(),
        sample_classes: classes,
        point_size: 8.0,
        phase,
        first_iteration: false,
    }
}

/// Return the legend of a series panel: every state and class, and a title.
fn series_legend(title: String, states: &[RegionState]) -> EvolutionLegend {
    EvolutionLegend {
        show: true,
        title,
        states: Some(states.to_vec()),
        classes: Some(EvolutionSampleClass::ALL.to_vec()),
    }
}

/// Return the legend of a single figure: the states and classes drawn in the panel.
fn single_legend() -> EvolutionLegend {
    EvolutionLegend {
        show: true,
        title: RULE.into(),
        states: None,
        classes: None,
    }
}

/// Return the start-anchored text elements `<text x=".." y="..">`, optionally with a
/// `font-size`, without other attributes (the legend lines and the panel titles), as
/// `(x, size, markup)`. A text without its own size has the 14-pixel size of the root group.
fn start_texts(svg: &str) -> Vec<(f64, f64, String)> {
    svg.split("<text x=\"")
        .skip(1)
        .filter_map(|rest| {
            let (x, rest) = rest.split_once('"')?;
            let rest = rest.strip_prefix(" y=\"")?;
            let (_, rest) = rest.split_once('"')?;
            let (size, rest) = match rest.strip_prefix(" font-size=\"") {
                Some(sized) => {
                    let (size, rest) = sized.split_once('"')?;
                    (size.parse().ok()?, rest)
                }
                None => (14.0, rest),
            };
            let markup = rest.strip_prefix('>')?.split("</text>").next()?;
            Some((x.parse().ok()?, size, markup.to_string()))
        })
        .collect()
}

/// Assert that every start-anchored text of `svg` lies inside `[0, width]` by the crate's text
/// width estimate at its drawn size (14 pixels at the default options), and that each line of
/// `expected` is one of these texts (a scene point entry may end with its count, such as " (1)").
fn assert_inside(svg: &str, width: f64, expected: &[&str], case: &str) {
    let texts = start_texts(svg);
    for (x, size, markup) in &texts {
        let end = x + text_width(markup, *size);
        assert!(
            *x >= 0.0 && end <= width,
            "{case}: the line {markup:?} spans [{x:.2}, {end:.2}], outside [0, {width}]"
        );
    }
    for label in expected {
        for line in label.split('\n') {
            assert!(
                texts.iter().any(
                    |(_, _, markup)| markup == line || markup.starts_with(&format!("{line} ("))
                ),
                "{case}: no legend line {line:?}"
            );
        }
    }
}

/// Return the labels of every sample class.
fn class_labels() -> Vec<&'static str> {
    EvolutionSampleClass::ALL
        .iter()
        .map(|class| class.label())
        .collect()
}

/// The series panels keep every legend line inside them: the 305-pixel panel of two coordinates,
/// the 760-pixel panel of one coordinate, and the 380-pixel scene of three coordinates, each with
/// every region state, every sample class, and the longest title. A series names the grown and
/// the before-trim state with one key "region before trimming", and a one-coordinate legend names
/// only the sample classes. Fixture: [`panel`]; heights that hold the whole legend.
///
/// Regression: the label "not acceptable, inside the trimmed region, excluded by another
/// component" was one line wider than the panel. It started at x = 24 and ended near x = 489 in
/// the 305-pixel panel, and it started at x = -43.78 in the 380-pixel scene.
#[test]
fn series_legend_lines_stay_inside_their_panels() {
    use RegionState::{BeforeTrim, Grown, Initial, Trimmed};
    let all = [Initial, Grown, BeforeTrim, Trimmed];
    let mut expected: Vec<&str> = vec![Initial.label(), BeforeTrim.label(), Trimmed.label()];
    expected.extend(class_labels());
    let title = format!("component 1; {RULE}");
    for (d, width, height) in [(2, 305, 700), (1, 760, 700)] {
        let figure = component_evolution_svg(
            &panel(d, SsoPhase::Exploration, &[Initial, Grown, Trimmed]),
            &series_legend(title.clone(), &all),
            &PlotOptions {
                width,
                height,
                ..PlotOptions::default()
            },
        )
        .unwrap();
        // One coordinate names no region state in its legend: its rows name the states.
        let keys = if d == 1 {
            &expected[3..]
        } else {
            &expected[..]
        };
        assert_inside(&figure.svg, f64::from(width), keys, &format!("{d}D series"));
    }
    let scene = component_evolution_scene(
        &panel(3, SsoPhase::Exploration, &[Grown, Trimmed]),
        &series_legend(
            format!("component 1\n{}", RULE.replacen(": ", ":\n", 1)),
            &[Grown, BeforeTrim, Trimmed],
        ),
    )
    .unwrap();
    let camera = Camera3d {
        normalize_axes: true,
        ..Camera3d::default()
    };
    let figure = scene3d_svg(
        &scene,
        &camera,
        &PlotOptions {
            width: 380,
            height: 700,
            ..PlotOptions::default()
        },
    )
    .unwrap();
    assert_inside(&figure.svg, 380.0, &expected[1..], "3D series");
}

/// The single figures keep every legend line inside them, also with the merged keys of equal
/// drawings: 660 x 660 pixels for two coordinates (exploration and consolidation), 780 x 490 for
/// one, and an 800 x 440 scene for three. Fixture: [`panel`] with empty slices, so the region
/// keys merge.
///
/// Regression: a legend line that leaves a single figure.
#[test]
fn single_figure_legend_lines_stay_inside_their_figures() {
    use RegionState::{BeforeTrim, Grown, Initial, Trimmed};
    let mut expected = class_labels();
    expected.push("region after trimming\n(trimming removed nothing visible)");
    let size = |width: u32, height: u32| PlotOptions {
        width,
        height,
        ..PlotOptions::default()
    };
    let exploration = component_evolution_svg(
        &panel(2, SsoPhase::Exploration, &[Initial, Grown, Trimmed]),
        &single_legend(),
        &size(660, 660),
    )
    .unwrap();
    assert_inside(&exploration.svg, 660.0, &expected, "2D exploration");
    let consolidation = component_evolution_svg(
        &panel(2, SsoPhase::Consolidation, &[Initial, BeforeTrim, Trimmed]),
        &single_legend(),
        &size(660, 660),
    )
    .unwrap();
    let mut merged = expected.clone();
    merged.push("region at the start\nand before trimming");
    assert_inside(&consolidation.svg, 660.0, &merged, "2D consolidation");
    let one = component_evolution_svg(
        &panel(1, SsoPhase::Exploration, &[Initial, Grown, Trimmed]),
        &single_legend(),
        &size(780, 490),
    )
    .unwrap();
    assert_inside(&one.svg, 780.0, &class_labels(), "1D");
    let scene = component_evolution_scene(
        &panel(3, SsoPhase::Exploration, &[Grown, Trimmed]),
        &single_legend(),
    )
    .unwrap();
    let three = scene3d_svg(&scene, &Camera3d::default(), &size(800, 440)).unwrap();
    assert_inside(&three.svg, 800.0, &expected, "3D");
}
