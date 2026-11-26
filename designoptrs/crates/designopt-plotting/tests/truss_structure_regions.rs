//! Region layers of the truss structure figure draw their slices and boxes at the movable nodes,
//! below the trusses, count them, and reject invalid layers before drawing. No windows are
//! created.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_plotting::style::{GOOD_COLOR, NEUTRAL_COLOR, PURPLE};
use designopt_plotting::*;
use ndarray::{Array1, Array2, ArrayView2, array};

/// Parse the SVG to its end, so a malformed document fails the test.
fn check_xml(plot: &SvgPlot) {
    let mut reader = quick_xml::Reader::from_str(&plot.svg);
    loop {
        if reader.read_event().unwrap() == quick_xml::events::Event::Eof {
            break;
        }
    }
}

/// Return the slice of a box region `|x_i - c_i| <= h` over the envelope `c ± 2h`, with every
/// coordinate displayed: the classifier labels a row inside the box and scores it with the largest
/// scaled excess, so the boundary is exact at the box faces.
fn box_slice(center: &[f64], half_width: f64, step_size: f64) -> CandidateSliceData {
    let dimension = center.len();
    let lower: Array1<f64> = center.iter().map(|c| c - 2.0 * half_width).collect();
    let upper: Array1<f64> = center.iter().map(|c| c + 2.0 * half_width).collect();
    let envelope = DesignBox::new(lower, upper).unwrap();
    let mut classifier = |rows: ArrayView2<'_, f64>| -> Result<(Vec<bool>, Vec<f64>)> {
        let scores: Vec<f64> = rows
            .rows()
            .into_iter()
            .map(|row| {
                row.iter()
                    .zip(center)
                    .map(|(x, c)| (x - c).abs() / half_width - 1.0)
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect();
        Ok((scores.iter().map(|s| *s <= 0.0).collect(), scores))
    };
    candidate_slice(
        &envelope,
        &envelope,
        &(0..dimension).collect::<Vec<_>>(),
        center,
        &mut classifier,
        &CandidatePlotOptions {
            step_size: Some(step_size),
            ..CandidatePlotOptions::default()
        },
    )
    .unwrap()
}

/// The 4-bar planar truss: one movable node (node 1), pinned at nodes 0 and 3, loaded at node 1.
struct FourBar {
    nodes: Array2<f64>,
    prescribed: Array2<f64>,
    forces: Array2<f64>,
    members: [[usize; 2]; 4],
}

impl FourBar {
    /// Return the 4-bar fixture of the truss structure tests.
    fn new() -> Self {
        let free = f64::NAN;
        Self {
            nodes: array![[0.0, 0.0], [free, free], [1.0, 1.0], [0.0, 1.0]],
            prescribed: array![[0.0, 0.0], [free, free], [free, free], [0.0, 0.0]],
            forces: array![[0.0, 0.0], [0.0, -60000.0], [0.0, 0.0], [0.0, 0.0]],
            members: [[0, 1], [1, 2], [2, 3], [1, 3]],
        }
    }

    /// Return the structure data with the supports, the load, and the initial design `[1, 0.5]`.
    fn data(&self) -> TrussStructureData<'_> {
        TrussStructureData {
            node_forces: Some(self.forces.view()),
            prescribed_displacements: Some(self.prescribed.view()),
            initial_design: Some(&[1.0, 0.5]),
            ..TrussStructureData::new(self.nodes.view(), &self.members)
        }
    }
}

/// The 12-bar spatial truss: three movable nodes (nodes 3 to 5), pinned at nodes 0 to 2, loaded
/// at node 6.
struct TwelveBar {
    nodes: Array2<f64>,
    forces: Array2<f64>,
    members: [[usize; 2]; 12],
}

impl TwelveBar {
    /// Return the 12-bar fixture of the truss structure tests.
    fn new() -> Self {
        let free = f64::NAN;
        let mut forces = Array2::zeros((7, 3));
        forces[[6, 2]] = -60000.0;
        Self {
            nodes: array![
                [0.0, 0.0, 0.0],
                [0.0, 0.5, 1.0],
                [0.0, 1.0, 0.0],
                [free, free, free],
                [free, free, free],
                [free, free, free],
                [2.0, 0.5, 0.5]
            ],
            forces,
            members: [
                [0, 3],
                [1, 4],
                [2, 5],
                [0, 4],
                [2, 3],
                [2, 4],
                [3, 4],
                [4, 5],
                [3, 5],
                [3, 6],
                [4, 6],
                [5, 6],
            ],
        }
    }
}

/// The initial design of the 12-bar fixture: nodes 3, 4, and 5 in node-row order.
const TWELVE_BAR_DESIGN: [f64; 9] = [1.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0, 1.0, 0.0];

/// A layer draws its slice in one translucent group and its box outline below the member lines,
/// counts the slice triangles and the box outline, and names itself in the count note and the
/// legend.
///
/// Fixture: the 4-bar truss with the initial design `[1, 0.5]` and one purple layer at node 1: the
/// box `[0.8, 1.2] x [0.3, 0.7]` and the 2D slice of the box region `|x - (1, 0.5)| <= 0.1` (step
/// 0.25). Expected: the SVG parses; the group `<g opacity="0.25">` and the 2.8-pixel box outline
/// come before the first member line (the round-capped result paths); `plotted` = 4 members + the
/// slice triangles + 1 outline; the count note ends with `"; region layers: 1"`; the legend names
/// the layer. Regression: lost, misplaced (above the truss), or uncounted layers.
#[test]
fn region_layers_draw_slices_and_boxes_below_the_truss() {
    let truss = FourBar::new();
    let slice = box_slice(&[1.0, 0.5], 0.1, 0.25);
    assert!(!slice.filled_triangles.is_empty());
    let triangles = slice.filled_triangles.len();
    let layer = TrussRegionLayer {
        label: "planar-trimming component solution spaces".into(),
        color: PURPLE,
        opacity: 0.25,
        boxes: vec![[vec![0.8, 0.3], vec![1.2, 0.7]]],
        slices: vec![slice],
    };
    let style = TrussStructureOptions {
        show_legend: true,
        ..TrussStructureOptions::default()
    };
    let plot =
        truss_structure_with_regions_svg(&truss.data(), &style, &[layer], &PlotOptions::default())
            .unwrap();
    check_xml(&plot);
    let group = plot.svg.find("<g opacity=\"0.25\">").expect("slice group");
    let outline = plot.svg.find("stroke-width=\"2.8\"").expect("box outline");
    let member = plot
        .svg
        .find("stroke-linecap=\"round\"")
        .expect("member line");
    assert!(group < member && outline < member);
    assert_eq!(plot.plotted, 4 + triangles + 1);
    assert!(
        plot.svg
            .contains("trusses shown: 1; members per truss: 4; region layers: 1")
    );
    assert!(
        plot.svg
            .contains("planar-trimming component solution spaces")
    );
}

/// Invalid layers are input errors before drawing: a slice count that is not one per movable
/// node, the color of good designs, and an opacity above one.
///
/// Fixture: the 4-bar truss (one movable node) with a valid base layer, changed once per case.
/// Regression: unchecked layers that draw at the wrong node, give green a second meaning, or write
/// an invalid opacity.
#[test]
fn region_layer_inputs_are_checked() {
    let truss = FourBar::new();
    let slice = box_slice(&[1.0, 0.5], 0.1, 0.5);
    let base = TrussRegionLayer {
        label: "region".into(),
        color: PURPLE,
        opacity: 0.25,
        boxes: Vec::new(),
        slices: vec![slice.clone()],
    };
    let cases = [
        TrussRegionLayer {
            slices: vec![slice.clone(), slice],
            ..base.clone()
        },
        TrussRegionLayer {
            color: GOOD_COLOR,
            ..base.clone()
        },
        TrussRegionLayer {
            opacity: 2.0,
            ..base.clone()
        },
    ];
    for layer in cases {
        let result = truss_structure_with_regions_svg(
            &truss.data(),
            &TrussStructureOptions::default(),
            &[layer],
            &PlotOptions::default(),
        );
        assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    }
    assert!(
        truss_structure_with_regions_svg(
            &truss.data(),
            &TrussStructureOptions::default(),
            &[base],
            &PlotOptions::default(),
        )
        .is_ok()
    );
}

/// The scene of a spatial figure holds the wall triangles and one triangle per slice face, and
/// its only extra lines are the twelve edges of each box, so no slice adds a mesh edge.
///
/// Fixture: the 12-bar truss with its initial design and one neutral layer with one 3D box slice
/// (step 0.5) and one box per movable node. Expected: triangles = 2 wall triangles + the slice
/// faces; lines = the lines of the scene without layers + 12 × 3; the scene legend ends with the
/// layer entry as a surface. With `show_supports` the scene is an input error. Regression: lost
/// slice faces, a mesh-edge style that hides the truss, or a scene that silently drops supports.
#[test]
fn truss_structure_scene_holds_region_triangles() {
    let truss = TwelveBar::new();
    let data = TrussStructureData {
        node_forces: Some(truss.forces.view()),
        initial_design: Some(&TWELVE_BAR_DESIGN),
        ..TrussStructureData::new(truss.nodes.view(), &truss.members)
    };
    let slices: Vec<CandidateSliceData> = TWELVE_BAR_DESIGN
        .chunks(3)
        .map(|center| box_slice(center, 0.1, 0.5))
        .collect();
    let faces: usize = slices.iter().map(|slice| slice.faces.len()).sum();
    assert!(faces > 0);
    let boxes = TWELVE_BAR_DESIGN
        .chunks(3)
        .map(|c| {
            [
                c.iter().map(|v| v - 0.2).collect(),
                c.iter().map(|v| v + 0.2).collect(),
            ]
        })
        .collect();
    let layer = TrussRegionLayer {
        label: "box solution space".into(),
        color: NEUTRAL_COLOR,
        opacity: 0.2,
        boxes,
        slices,
    };
    let style = TrussStructureOptions {
        show_legend: true,
        ..TrussStructureOptions::default()
    };
    let plain = truss_structure_scene(&data, &style, &[]).unwrap();
    let scene = truss_structure_scene(&data, &style, std::slice::from_ref(&layer)).unwrap();
    assert_eq!(plain.triangles.len(), 2);
    assert_eq!(scene.triangles.len(), 2 + faces);
    assert_eq!(scene.lines.len(), plain.lines.len() + 12 * 3);
    let last = scene.legend.last().expect("legend entry");
    assert_eq!(last.label, "box solution space");
    assert_eq!(last.symbol, SceneSymbol::Surface);
    let supports = TrussStructureOptions {
        show_supports: true,
        ..style
    };
    assert!(matches!(
        truss_structure_scene(&data, &supports, &[layer]),
        Err(DesignOptError::InvalidInput(_))
    ));
}
