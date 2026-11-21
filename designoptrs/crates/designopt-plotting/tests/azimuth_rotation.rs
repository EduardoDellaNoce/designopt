//! Protects the azimuth rotation schedule, its frame size, and its errors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    AzimuthRotationOptions, Camera3d, DesignOptError, Line3d, LinePattern, PlotOptions, Point3d,
    Scene3d, azimuth_rotation_frame,
};
use serde_json::Value;
use std::path::Path;

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// The 12 edges of the box [0, 2] x [0, 1] x [0, 0.5] and one point at the corner (2, 1, 0.5).
fn box_scene() -> Scene3d {
    let corner = |c: usize| {
        [
            if c & 1 == 1 { 2.0 } else { 0.0 },
            if c & 2 == 2 { 1.0 } else { 0.0 },
            if c & 4 == 4 { 0.5 } else { 0.0 },
        ]
    };
    let mut scene = Scene3d::default();
    for a in 0..8_usize {
        for bit in [1, 2, 4] {
            if a & bit == 0 {
                scene.lines.push(Line3d {
                    points: [corner(a), corner(a | bit)],
                    color: designopt_plotting::style::BLUE,
                    width: 1.8,
                    pattern: LinePattern::Solid,
                });
            }
        }
    }
    scene.points.push(Point3d {
        position: corner(7),
        color: designopt_plotting::style::BLUE,
        radius: 4.0,
    });
    scene
}

/// Return the `width` and `height` attributes of the root `<svg>` element.
fn root_size(svg: &str) -> (String, String) {
    let mut reader = quick_xml::Reader::from_str(svg);
    loop {
        match reader.read_event().unwrap() {
            quick_xml::events::Event::Start(tag) if tag.name().as_ref() == b"svg" => {
                let value = |key: &[u8]| {
                    let attribute = tag
                        .attributes()
                        .map(|attribute| attribute.unwrap())
                        .find(|attribute| attribute.key.as_ref() == key)
                        .expect("root size attribute");
                    std::str::from_utf8(&attribute.value).unwrap().to_owned()
                };
                return (value(b"width"), value(b"height"));
            }
            quick_xml::events::Event::Eof => panic!("no svg element"),
            _ => {}
        }
    }
}

/// Return an optional number of a vector case.
fn optional(case: &Value, key: &str) -> Option<f64> {
    case[key].as_f64()
}

/// Every recorded DesignOptPy schedule gives the same frame count, elevation, and azimuths.
///
/// Fixture: `G198-azimuth-rotation-schedule.json`; each case starts from a camera at the recorded
/// current view and renders every frame of the box scene. Tolerance: frame count exact; elevation
/// `1e-12` degrees; azimuth `1e-9` degrees as the angle difference to the unwrapped DesignOptPy
/// azimuth reduced to `[-180, 180)` (DesignOptPy passes 360, which wraps to 0). The error cases
/// give `InvalidInput` from `frame_count` or from the first frame.
/// Regression: a different frame count (rounding rule), a repeated end frame, or a wrong
/// camera-position conversion.
#[test]
fn rotation_views_match_the_reference_schedule() {
    let vector = reference_vector("G198-azimuth-rotation-schedule.json");
    let scene = box_scene();
    for case in vector["cases"].as_array().expect("cases") {
        let camera = Camera3d {
            azimuth: case["current_azimuth"].as_f64().unwrap(),
            elevation: case["current_elevation"].as_f64().unwrap(),
            ..Camera3d::default()
        };
        let rotation = AzimuthRotationOptions {
            initial_azimuth: optional(case, "initial_azimuth"),
            elevation: optional(case, "elevation"),
            camera_position: case["camera_position"]
                .as_array()
                .map(|position| std::array::from_fn(|i| position[i].as_f64().expect("coordinate"))),
            duration: case["duration"].as_f64().unwrap(),
            frames_per_second: case["frames_per_second"].as_f64().unwrap(),
        };
        let context = format!("{case}");
        if case.get("error").is_some() {
            let first = rotation.frame_count().and_then(|_| {
                azimuth_rotation_frame(&scene, &camera, &rotation, &PlotOptions::default(), 0)
            });
            assert!(
                matches!(first, Err(DesignOptError::InvalidInput(_))),
                "{context}"
            );
            continue;
        }
        let count = rotation.frame_count().unwrap();
        assert_eq!(
            count as u64,
            case["frame_count"].as_u64().unwrap(),
            "{context}"
        );
        let elevations = case["elevations"].as_array().unwrap();
        let azimuths = case["azimuths"].as_array().unwrap();
        for k in 0..count {
            let frame =
                azimuth_rotation_frame(&scene, &camera, &rotation, &PlotOptions::default(), k)
                    .unwrap();
            assert_eq!(frame.index, k);
            let elevation = elevations[k].as_f64().unwrap();
            assert!(
                (frame.camera.elevation - elevation).abs() <= 1e-12,
                "{context} frame {k}"
            );
            let difference = (frame.camera.azimuth - azimuths[k].as_f64().unwrap() + 180.0)
                .rem_euclid(360.0)
                - 180.0;
            assert!(difference.abs() <= 1e-9, "{context} frame {k}");
            assert!((0.0..360.0).contains(&frame.camera.azimuth), "{context}");
            assert!(frame.plot.svg.contains("orthographic view, azimuth"));
        }
    }
}

/// All frames of one turn have the root width and height of the first frame, also at the figure
/// widths where the camera note of some azimuths wraps into two lines, and for an azimuth whose
/// text is very long.
///
/// Fixture: the box scene, 8 frames (duration 1 s at 8 frames per second) from the default camera
/// and from the start azimuth 1e-7 degrees, at the default options and at widths from 400 to 480
/// pixels; near 440 pixels the note wraps for some azimuth texts and not for others.
/// Regression: frames that change size, which a GIF or a frame slider cannot show.
#[test]
fn rotation_frames_keep_one_size() {
    let scene = box_scene();
    let camera = Camera3d::default();
    let turn = |initial_azimuth: Option<f64>, options: &PlotOptions| {
        let rotation = AzimuthRotationOptions {
            initial_azimuth,
            duration: 1.0,
            frames_per_second: 8.0,
            ..AzimuthRotationOptions::default()
        };
        assert_eq!(rotation.frame_count().unwrap(), 8);
        let sizes: Vec<(String, String)> = (0..8)
            .map(|k| {
                let frame = azimuth_rotation_frame(&scene, &camera, &rotation, options, k).unwrap();
                assert_eq!((frame.plot.plotted, frame.plot.skipped), (13, 0));
                root_size(&frame.plot.svg)
            })
            .collect();
        assert!(
            sizes.iter().all(|size| *size == sizes[0]),
            "width {}: {sizes:?}",
            options.width
        );
    };
    turn(None, &PlotOptions::default());
    for width in (400..=480).step_by(4) {
        let options = PlotOptions {
            width,
            ..PlotOptions::default()
        };
        turn(None, &options);
        turn(Some(1e-7), &options);
    }
}

/// An angle without effect and a frame outside the turn are input errors.
///
/// Fixture: `camera_position` `[1, 1, 1]` with `initial_azimuth` 10, and frame index 4 of a
/// 4-frame turn. The vector file cannot hold the first case, because DesignOptPy gains that
/// rule in the same sub-wave.
/// Regression: an angle without effect accepted silently, or a frame outside the turn rendered.
#[test]
fn invalid_rotation_requests_are_rejected() {
    let scene = box_scene();
    let camera = Camera3d::default();
    let options = PlotOptions::default();
    let combined = AzimuthRotationOptions {
        camera_position: Some([1.0, 1.0, 1.0]),
        initial_azimuth: Some(10.0),
        ..AzimuthRotationOptions::default()
    };
    assert!(matches!(
        combined.validate(),
        Err(DesignOptError::InvalidInput(_))
    ));
    assert!(matches!(
        azimuth_rotation_frame(&scene, &camera, &combined, &options, 0),
        Err(DesignOptError::InvalidInput(_))
    ));
    let rotation = AzimuthRotationOptions {
        duration: 1.0,
        frames_per_second: 4.0,
        ..AzimuthRotationOptions::default()
    };
    let count = rotation.frame_count().unwrap();
    assert_eq!(count, 4);
    assert!(azimuth_rotation_frame(&scene, &camera, &rotation, &options, count - 1).is_ok());
    assert!(matches!(
        azimuth_rotation_frame(&scene, &camera, &rotation, &options, count),
        Err(DesignOptError::InvalidInput(_))
    ));
}
