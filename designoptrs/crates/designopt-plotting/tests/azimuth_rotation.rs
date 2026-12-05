//! Protects the azimuth rotation schedule, its frame size, and its errors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    AxesOptions, AzimuthRotationOptions, Camera3d, DesignOptError, FigureOptions, Line3d,
    LinePattern, Point3d, Scene3d, azimuth_rotation_frame,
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

/// Every recorded DesignOptPy rotation schedule gives the same frame count and angles.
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
                azimuth_rotation_frame(
                    &scene,
                    &camera,
                    &rotation,
                    &FigureOptions::default(),
                    &AxesOptions::default(),
                    0,
                )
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
            let frame = azimuth_rotation_frame(
                &scene,
                &camera,
                &rotation,
                &FigureOptions::default(),
                &AxesOptions::default(),
                k,
            )
            .unwrap();
            assert_eq!(frame.index, k);
            let elevation = elevations[k].as_f64().unwrap();
            assert!(
                (frame.camera.elevation - elevation).abs() <= 1e-12,
                "{context} frame {k}"
            );
            // Compare angles modulo 360: DesignOptPy records 360 where the native frame wraps to 0.
            let difference = (frame.camera.azimuth - azimuths[k].as_f64().unwrap() + 180.0)
                .rem_euclid(360.0)
                - 180.0;
            assert!(difference.abs() <= 1e-9, "{context} frame {k}");
            assert!((0.0..360.0).contains(&frame.camera.azimuth), "{context}");
            assert!(frame.plot.svg.contains("orthographic view, azimuth"));
        }
    }
}

/// All frames of one turn keep the root size of the first frame, also where the camera note wraps.
#[test]
fn rotation_frames_keep_one_size() {
    let scene = box_scene();
    let camera = Camera3d::default();
    let turn = |initial_azimuth: Option<f64>, options: &FigureOptions| {
        let rotation = AzimuthRotationOptions {
            initial_azimuth,
            duration: 1.0,
            frames_per_second: 8.0,
            ..AzimuthRotationOptions::default()
        };
        assert_eq!(rotation.frame_count().unwrap(), 8);
        let sizes: Vec<(String, String)> = (0..8)
            .map(|k| {
                let frame = azimuth_rotation_frame(
                    &scene,
                    &camera,
                    &rotation,
                    options,
                    &AxesOptions::default(),
                    k,
                )
                .unwrap();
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
    turn(None, &FigureOptions::default());
    // Near 440 pixels the camera note wraps for some azimuth texts and not for others.
    for width in (400..=480).step_by(4) {
        let options = FigureOptions {
            width,
            ..FigureOptions::default()
        };
        turn(None, &options);
        turn(Some(1e-7), &options);
    }
}

/// An angle without effect and a frame outside the turn are input errors.
#[test]
fn invalid_rotation_requests_are_rejected() {
    let scene = box_scene();
    let camera = Camera3d::default();
    let options = FigureOptions::default();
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
        azimuth_rotation_frame(
            &scene,
            &camera,
            &combined,
            &options,
            &AxesOptions::default(),
            0
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
    let rotation = AzimuthRotationOptions {
        duration: 1.0,
        frames_per_second: 4.0,
        ..AzimuthRotationOptions::default()
    };
    let count = rotation.frame_count().unwrap();
    assert_eq!(count, 4);
    assert!(
        azimuth_rotation_frame(
            &scene,
            &camera,
            &rotation,
            &options,
            &AxesOptions::default(),
            count - 1
        )
        .is_ok()
    );
    assert!(matches!(
        azimuth_rotation_frame(
            &scene,
            &camera,
            &rotation,
            &options,
            &AxesOptions::default(),
            count
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
}
