//! The 3D scene counts designs only, draws its glyphs and line patterns as asked, and labels its
//! open box with the zero and end ticks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::{BAD_COLOR, BLUE, NEUTRAL_COLOR};
use designopt_plotting::{
    AxesOptions, Camera3d, CompressionStyle, FigureOptions, Label3d, Line3d, LineLayer,
    LinePattern, Point3d, PointRole, Scene3d, SceneLegendEntry, SceneMarker, SceneSymbol,
    Triangle3d, TrussData, TrussPlotOptions, TrussStructureData, TrussStructureOptions,
    TrussTextStyle, scene3d_svg, truss_diagnostic_svg, truss_structure_svg,
};
use ndarray::array;

/// Return a point of the given glyph and role.
fn point(position: [f64; 3], color: [u8; 3], marker: SceneMarker, role: PointRole) -> Point3d {
    Point3d {
        position,
        color,
        radius: 3.0,
        opacity: 1.0,
        marker,
        role,
    }
}

/// Return the SVG of `scene` from the default camera.
fn draw(scene: &Scene3d, normalize_axes: bool) -> String {
    let camera = Camera3d {
        normalize_axes,
        ..Camera3d::default()
    };
    scene3d_svg(
        scene,
        &camera,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap()
    .svg
}

/// The left-out label note and the count note wrap on their own lines inside the figure.
#[test]
fn left_out_label_note_does_not_cross_the_count_note() {
    let mut scene = Scene3d {
        axis_limits: Some([[0.0, 10.0]; 3]),
        ..Scene3d::default()
    };
    for k in 0..5 {
        let position = [5.0 + 0.01 * k as f64, 5.0, 5.0];
        scene
            .points
            .push(point(position, BLUE, SceneMarker::Disc, PointRole::Design));
        scene.labels.push(Label3d {
            position,
            text: format!("design {k}"),
        });
    }
    scene.points.push(point(
        [f64::NAN, 5.0, 5.0],
        BLUE,
        SceneMarker::Disc,
        PointRole::Design,
    ));
    let default = FigureOptions::default();
    let narrow = FigureOptions {
        width: 340,
        height: 400,
        legend_font_size: 24.0,
        ..FigureOptions::default()
    };
    for (figure, wrapped) in [(default, false), (narrow, true)] {
        let svg = scene3d_svg(
            &scene,
            &Camera3d::default(),
            &figure,
            &AxesOptions::default(),
        )
        .unwrap()
        .svg;
        // The baseline and the content of each text element, in document order.
        let texts: Vec<(f64, &str)> = svg
            .split("<text ")
            .skip(1)
            .filter_map(|element| {
                let rest = &element[element.find(" y=\"")? + 4..];
                let content = &element[element.find('>')? + 1..element.find("</text>")?];
                Some((rest[..rest.find('"')?].parse().ok()?, content))
            })
            .collect();
        let count = texts
            .iter()
            .position(|(_, content)| content.starts_with("designs shown"))
            .expect("the count note");
        let lines: Vec<&str> = texts[count..].iter().map(|(_, line)| *line).collect();
        assert_eq!(lines.join(" "), "designs shown: 5; omitted as nonfinite: 1");
        let bottom = texts.last().expect("a text").0;
        assert!(
            bottom <= f64::from(figure.height),
            "{bottom} below the figure"
        );
        let first = texts
            .iter()
            .position(|(_, content)| content.starts_with("labels left out"))
            .expect("the left-out label note");
        let note: Vec<&str> = texts[first..count].iter().map(|(_, line)| *line).collect();
        assert_eq!(note.join(" "), "labels left out because they overlap: 4");
        assert_eq!(note.len() > 1, wrapped, "{note:?}");
        // Each line, also the last note line above the count line, is one legend size lower.
        for pair in texts[first..].windows(2) {
            assert!(pair[1].0 - pair[0].0 >= figure.legend_font_size, "{pair:?}");
        }
    }
}

/// The footer counts the 150 designs, not the support-vector rings drawn over 84 of them.
#[test]
fn footer_counts_designs_not_marks() {
    let position = |k: usize| {
        let t = k as f64;
        [t.sin(), (1.3 * t).cos(), (0.7 * t).sin()]
    };
    let mut scene = Scene3d::default();
    scene
        .points
        .extend((0..150).map(|k| point(position(k), BLUE, SceneMarker::Disc, PointRole::Design)));
    // One nonfinite design makes the count note appear.
    scene.points.push(point(
        [f64::NAN, 0.0, 0.0],
        BLUE,
        SceneMarker::Disc,
        PointRole::Design,
    ));
    scene.points.extend((0..84).map(|k| {
        point(
            position(k),
            NEUTRAL_COLOR,
            SceneMarker::Ring,
            PointRole::Mark,
        )
    }));
    scene.legend = vec![
        SceneLegendEntry {
            label: "accepted".into(),
            color: BLUE,
            symbol: SceneSymbol::Point,
            count: true,
        },
        SceneLegendEntry {
            label: "support vector".into(),
            color: NEUTRAL_COLOR,
            symbol: SceneSymbol::Point,
            count: true,
        },
    ];
    let svg = draw(&scene, false);
    assert!(svg.contains("designs shown: 150; omitted as nonfinite: 1"));
    assert!(svg.contains(">accepted (150)<"));
    assert!(svg.contains(">support vector (84)<"));

    // Without `count`, the entry shows its label only.
    scene.legend[1].count = false;
    assert!(draw(&scene, false).contains(">support vector<"));
}

/// A ring is an open circle; a cross and a disc stay filled glyphs.
#[test]
fn ring_marker_is_open() {
    let scene = Scene3d {
        points: vec![point(
            [0.0; 3],
            BAD_COLOR,
            SceneMarker::Ring,
            PointRole::Mark,
        )],
        ..Scene3d::default()
    };
    let svg = draw(&scene, false);
    let data = &svg[svg.find("<g clip-path=\"url(#data)\">").unwrap()..];
    assert!(data.contains("<circle") && data.contains("fill=\"none\" stroke=\"#ee6677\""));
}

/// Dashes and dots grow with the line width, so the dots of a wide line stay apart.
#[test]
fn line_patterns_scale_with_width() {
    let line = |pattern: LinePattern, width: f64| Line3d {
        points: [[0.0; 3], [1.0, 1.0, 1.0]],
        color: BLUE,
        width,
        pattern,
        opacity: 1.0,
        layer: LineLayer::Data,
    };
    let scene = Scene3d {
        lines: vec![
            line(LinePattern::Dotted, 3.0),
            line(LinePattern::Dashed, 2.0),
            line(LinePattern::Dashed, 0.001),
        ],
        ..Scene3d::default()
    };
    let svg = draw(&scene, false);
    assert!(svg.contains("stroke-dasharray=\"3.00 6.00\""));
    assert!(svg.contains("stroke-dasharray=\"6.00 4.00\""));
    // A thin line keeps positive dash lengths.
    assert!(svg.contains("stroke-dasharray=\"3.000e-3 2.000e-3\""));
}

/// A translucent face behind a marker is painted before it, even when a nearer face of the same
/// surface lies elsewhere on the screen.
#[test]
fn translucent_faces_sort_by_depth_with_markers() {
    let face = |z: f64, [x, y]: [f64; 2]| Triangle3d {
        points: [
            [x - 1.0, y - 1.0, z],
            [x + 1.0, y - 1.0, z],
            [x, y + 1.0, z],
        ],
        color: BLUE,
        opacity: 0.5,
        closed_surface: false,
    };
    // From above, the depth is z: the far face covers the marker, the near face lies apart.
    let scene = Scene3d {
        points: vec![point(
            [0.0; 3],
            BAD_COLOR,
            SceneMarker::Disc,
            PointRole::Mark,
        )],
        triangles: vec![face(-1.0, [0.0, 0.0]), face(1.0, [5.0, 5.0])],
        ..Scene3d::default()
    };
    let camera = Camera3d {
        azimuth: 0.0,
        elevation: 90.0,
        ..Camera3d::default()
    };
    let svg = scene3d_svg(
        &scene,
        &camera,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap()
    .svg;
    let data = &svg[svg.find("<g clip-path=\"url(#data)\">").unwrap()..];
    let marker = data.find("fill=\"#ee6677\"").expect("marker");
    let surface = data.find("<g opacity=\"0.500\"").expect("surface group");
    assert!(surface < marker, "the far face is painted after the marker");
}

/// A tilted translucent face orders with a marker by its plane depth at the marker.
#[test]
fn tilted_face_orders_by_its_plane_at_the_marker() {
    // From above, the depth is z, and the face plane reaches z = -0.5 at the marker's place.
    let svg = |marker_z: f64| {
        let scene = Scene3d {
            points: vec![point(
                [0.0, -0.5, marker_z],
                BAD_COLOR,
                SceneMarker::Disc,
                PointRole::Mark,
            )],
            triangles: vec![Triangle3d {
                points: [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [0.0, 1.0, 1.0]],
                color: BLUE,
                opacity: 0.5,
                closed_surface: false,
            }],
            ..Scene3d::default()
        };
        let camera = Camera3d {
            azimuth: 0.0,
            elevation: 90.0,
            ..Camera3d::default()
        };
        scene3d_svg(
            &scene,
            &camera,
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap()
        .svg
    };
    let face_first = |svg: &str| {
        let data = &svg[svg.find("<g clip-path=\"url(#data)\">").unwrap()..];
        data.find("<g opacity=\"0.500\"").unwrap() < data.find("fill=\"#ee6677\"").unwrap()
    };
    assert!(
        face_first(&svg(0.0)),
        "the face behind the marker covers it"
    );
    assert!(
        !face_first(&svg(-0.8)),
        "the face in front of the marker is under it"
    );
}

/// Exact screen overlaps order faces with marks that sampling or boxes misjudged.
#[test]
fn exact_overlaps_order_faces_and_marks() {
    let face = |points: [[f64; 3]; 3], opacity: f64| Triangle3d {
        points,
        color: BLUE,
        opacity,
        closed_surface: false,
    };
    let line = |points: [[f64; 3]; 2]| Line3d {
        points,
        color: BLUE,
        width: 2.5,
        pattern: LinePattern::Solid,
        opacity: 1.0,
        layer: LineLayer::Data,
    };
    let marker =
        |position: [f64; 3]| point(position, BAD_COLOR, SceneMarker::Disc, PointRole::Mark);
    // The SVG text of each item, in the order in which it must be painted.
    let translucent = "<g opacity=\"0.500\"";
    let opaque = "stroke-width=\"0.4\" stroke-linejoin=\"round\"/>";
    let segment = "stroke-width=\"2.5\"";
    let disc = "fill=\"#ee6677\"";
    // Each case: what it protects, its elevation, the scene, and the paint order (from above, the
    // depth is z; from elevation 0 and azimuth 0, the depth is x).
    let cases = [
        (
            "a segment that crosses only a thin tip of a face behind it",
            90.0,
            Scene3d {
                triangles: vec![face(
                    [[-0.5, -1.0, -1.0], [1.5, -1.0, -1.0], [0.5, 1.0, -1.0]],
                    0.5,
                )],
                lines: vec![line([[-2.0, 0.9, 0.0], [2.0, 0.9, 0.0]])],
                ..Scene3d::default()
            },
            vec![translucent, segment],
        ),
        (
            "faces whose centers lie outside each other",
            90.0,
            Scene3d {
                triangles: vec![
                    face(
                        [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]],
                        0.5,
                    ),
                    face([[1.0, 1.0, 0.0], [-1.2, 1.0, 0.0], [1.0, -1.2, 0.0]], 1.0),
                ],
                ..Scene3d::default()
            },
            vec![translucent, opaque],
        ),
        (
            "a marker and a segment whose boxes meet but whose footprints do not",
            90.0,
            Scene3d {
                triangles: vec![face(
                    [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]],
                    0.5,
                )],
                points: vec![marker([-0.7, 0.2, 0.5])],
                lines: vec![line([[-0.95, -0.95, -1.0], [3.0, 3.0, 3.0]])],
                ..Scene3d::default()
            },
            vec![segment, translucent, disc],
        ),
        (
            "a face seen edge-on behind a marker",
            0.0,
            Scene3d {
                triangles: vec![face(
                    [[-1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
                    0.5,
                )],
                points: vec![marker([2.0, 0.0, 0.0])],
                ..Scene3d::default()
            },
            vec![translucent, disc],
        ),
        (
            "a solid segment seen end-on, whose round cap lies in front of a face",
            0.0,
            Scene3d {
                triangles: vec![face(
                    [[-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, 0.0, 1.0]],
                    0.5,
                )],
                lines: vec![line([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])],
                ..Scene3d::default()
            },
            vec![translucent, segment],
        ),
    ];
    for (case, elevation, scene, order) in cases {
        let camera = Camera3d {
            azimuth: 0.0,
            elevation,
            ..Camera3d::default()
        };
        let svg = scene3d_svg(
            &scene,
            &camera,
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap()
        .svg;
        let data = &svg[svg.find("<g clip-path=\"url(#data)\">").unwrap()..];
        let places: Vec<usize> = order
            .iter()
            .map(|item| data.find(item).unwrap_or_else(|| panic!("{case}: {item}")))
            .collect();
        assert!(places.is_sorted(), "{case}: paint order {places:?}");
    }
}

/// Member-number chips at the top edge of a 3D truss without box axes stay inside the data area,
/// also at the largest font size.
#[test]
fn boxless_scene_keeps_large_label_chips_inside() {
    // From azimuth 0, the top member runs along y at one screen height: its number sits on the
    // upper edge of the projected truss. The truss is tall, so the height of the data area binds.
    let nodes = array![[0.0, 0.0, 1.0], [0.0, 0.5, 1.0], [0.0, 0.25, -3.0]];
    let connectivity = [[0, 1], [1, 2]];
    let mut style = TrussStructureOptions {
        show_axes: false,
        show_legend: false,
        show_wall: false,
        camera: Some(Camera3d {
            azimuth: 0.0,
            ..Camera3d::default()
        }),
        ..TrussStructureOptions::default()
    };
    style.initial_options.show_bar_numbers = true;
    style.initial_options.bar_number_options = TrussTextStyle {
        fontsize: Some(64.0),
        ..TrussTextStyle::default()
    };
    let svg = truss_structure_svg(
        &TrussStructureData::new(nodes.view(), &connectivity),
        &style,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap()
    .svg;
    // `tag` holds the attributes of one rect, after "<rect ".
    let number = |tag: &str, key: &str| -> f64 {
        let tag = format!(" {}", &tag[..tag.find("/>").unwrap()]);
        let start = tag.find(&format!(" {key}=\"")).expect(key) + key.len() + 3;
        tag[start..start + tag[start..].find('"').unwrap()]
            .parse()
            .unwrap()
    };
    let rect = |tag: &str| {
        let (x, y) = (number(tag, "x"), number(tag, "y"));
        [x, x + number(tag, "width"), y, y + number(tag, "height")]
    };
    let clip = svg
        .split("<clipPath id=\"data\"><rect ")
        .nth(1)
        .expect("clip");
    let [left, right, top, bottom] = rect(clip);
    let chips: Vec<[f64; 4]> = svg
        .split("<rect ")
        .skip(1)
        .filter(|tag| tag.contains("fill-opacity=\"0.92\""))
        .map(rect)
        .collect();
    assert_eq!(chips.len(), 2);
    for [x0, x1, y0, y1] in chips {
        assert!(
            x0 >= left && x1 <= right && y0 >= top && y1 <= bottom,
            "chip {:?} outside data area {:?}",
            [x0, x1, y0, y1],
            [left, right, top, bottom]
        );
    }
}

/// The box labels zero and both end ticks of every axis, also in a small view where the end
/// ticks of two axes meet at a shared box corner.
#[test]
fn box_ticks_keep_zero_and_ends() {
    let scene = Scene3d {
        points: vec![point([0.0; 3], BLUE, SceneMarker::Disc, PointRole::Design)],
        axis_limits: Some([[-6.0, 6.0]; 3]),
        ..Scene3d::default()
    };
    for size in [480, 320] {
        let svg = scene3d_svg(
            &scene,
            &Camera3d::default(),
            &FigureOptions {
                width: size,
                height: size,
                ..FigureOptions::default()
            },
            &AxesOptions::default(),
        )
        .unwrap()
        .svg;
        // Tick labels read as numbers, whatever decimals the axis takes ("5" or "5.0").
        let labels: Vec<f64> = svg
            .split('>')
            .filter_map(|part| part.split('<').next())
            .filter_map(|text| text.replace('\u{2212}', "-").parse::<f64>().ok())
            .collect();
        for value in [-5.0, 0.0, 5.0] {
            let count = labels.iter().filter(|&&label| label == value).count();
            assert_eq!(count, 3, "{size} pixels: {value}");
        }
    }
}

/// The note says only that the axes are normalized, and only when they are.
#[test]
fn note_names_only_the_axis_normalization() {
    let scene = Scene3d {
        points: vec![point(
            [0.0, 1.0, 2.0],
            BLUE,
            SceneMarker::Disc,
            PointRole::Design,
        )],
        ..Scene3d::default()
    };
    assert!(draw(&scene, true).contains("each axis normalized separately"));
    let plain = draw(&scene, false);
    assert!(!plain.contains("normalized") && !plain.contains("azimuth"));
}

/// The 3D truss diagnostic draws a compression member hollow, its white core directly after its
/// outline, and with the dashed style dashes it; tension members stay solid.
#[test]
fn compression_members_hollow_or_dashed_in_3d() {
    let nodes = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
    let draw = |compression_style: CompressionStyle| {
        let plot = truss_diagnostic_svg(
            &TrussData {
                node_positions: nodes.view(),
                connectivity: &[[0, 1], [1, 2]],
                cross_section_areas: None,
                element_response: Some(&[-1.0, 1.0]),
                node_displacements: None,
            },
            &TrussPlotOptions {
                camera: Some(Camera3d::default()),
                maximum_linewidth: 2.0,
                compression_style,
                ..TrussPlotOptions::default()
            },
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap();
        let data = &plot.svg[plot.svg.find("<g clip-path=\"url(#data)\">").unwrap()..];
        data.split("<path ")
            .skip(1)
            .filter(|tag| tag.contains("stroke-linecap"))
            .map(|tag| tag[..tag.find("/>").unwrap()].to_string())
            .collect::<Vec<_>>()
    };
    let members = draw(CompressionStyle::Hollow);
    let core = members
        .iter()
        .position(|tag| tag.contains("stroke=\"#ffffff\""))
        .expect("a white core");
    assert_eq!(members.len(), 3, "{members:?}");
    assert!(core > 0 && members[core].contains("stroke-width=\"2.1\""));
    assert!(members[core - 1].contains("stroke-width=\"5\""));
    // Each tag starts with its path data.
    let path = |tag: &str| tag[..tag.find(" fill").unwrap()].to_string();
    assert_eq!(path(&members[core]), path(&members[core - 1]));
    let members = draw(CompressionStyle::Dashed);
    let dashed = members
        .iter()
        .filter(|tag| tag.contains("stroke-dasharray"))
        .count();
    assert_eq!((dashed, members.len()), (1, 2), "{members:?}");
}

/// A face smaller than its seam stroke is ordered with a thin segment by their depths where they
/// overlap, not by the depth range of the face or by a face that covers only its center.
#[test]
fn small_face_is_ordered_with_a_segment_where_they_overlap() {
    // From above, the depth is z, and these limits draw about 2.74 pixels per unit, so the small
    // face is about 0.7 by 0.1 pixels. The segment crosses it at x = 0.15 k. Each case gives the
    // z of the small face corners, the z of the segment, an optional extra face, and whether the
    // small face lies in front of the segment where they overlap.
    let k = 0.365;
    let cover = Triangle3d {
        points: [[0.15, -20.0, 20.0], [20.0, 0.0, 20.0], [0.15, 20.0, 20.0]],
        color: BLUE,
        opacity: 0.5,
        closed_surface: false,
    };
    let cases = [
        // The face center lies behind the segment, the overlap in front of it.
        ([20.0, -10.0, -10.0], 5.0, None, true),
        // The same with z negated: the overlap lies behind the segment.
        ([-20.0, 10.0, 10.0], -5.0, None, false),
        // A nearer face of the same surface covers the small face center but not the segment.
        ([-10.0, -11.0, -11.0], 0.0, Some(cover), false),
    ];
    for (z, line_z, extra, in_front) in cases {
        let small = Triangle3d {
            points: [
                [0.0, 0.0, z[0]],
                [0.7 * k, 0.0, z[1]],
                [0.7 * k, 0.1 * k, z[2]],
            ],
            color: BLUE,
            opacity: 0.5,
            closed_surface: true,
        };
        let scene = Scene3d {
            triangles: std::iter::once(small).chain(extra).collect(),
            lines: vec![Line3d {
                points: [[0.15 * k, -20.0, line_z], [0.15 * k, 20.0, line_z]],
                color: NEUTRAL_COLOR,
                width: 0.1,
                pattern: LinePattern::Solid,
                opacity: 1.0,
                layer: LineLayer::Data,
            }],
            axis_limits: Some([[-50.0, 50.0]; 3]),
            ..Scene3d::default()
        };
        let camera = Camera3d {
            azimuth: 0.0,
            elevation: 90.0,
            ..Camera3d::default()
        };
        let svg = scene3d_svg(
            &scene,
            &camera,
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap()
        .svg;
        let data = &svg[svg.find("<g clip-path=\"url(#data)\">").unwrap()..];
        let segment = data.find("stroke-width=\"0.1\"").expect("the segment");
        let face = data.find("<g opacity=\"0.500\"").expect("the face");
        assert_eq!(segment < face, in_front, "small face corners at z = {z:?}");
    }
}
