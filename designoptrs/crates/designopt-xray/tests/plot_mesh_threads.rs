//! Check that the threads which build the sample meshes of the native window change no drawn frame.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "gui")]

use designopt_core::parallel::WorkerCount;
use designopt_xray::gui::XRayApp;
use designopt_xray::gui::egui::{self, Pos2, Rect, Vec2, epaint::Primitive};
use designopt_xray::{
    JobControl, MeasuresEvaluator, XRayDomain, XRaySession, compute_projections, demo,
};

/// Run one frame of a window `width` points wide in a new context.
/// Output: the clip rectangle and the mesh of every tessellated primitive, in paint order.
fn frame(app: &mut XRayApp, width: f32) -> Vec<(Rect, egui::Mesh)> {
    let context = egui::Context::default();
    let input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 900.0))),
        ..Default::default()
    };
    let output = context.run(input, |ctx| app.ui(ctx));
    context
        .tessellate(output.shapes, output.pixels_per_point)
        .into_iter()
        .map(|clipped| match clipped.primitive {
            Primitive::Mesh(mesh) => (clipped.clip_rect, mesh),
            Primitive::Callback(_) => panic!("the window paints no callback"),
        })
        .collect()
}

/// Three mesh threads draw the same frame, vertex for vertex, as the window thread alone.
///
/// The fixture has three projections of 1,500 samples, so a rebuild of all meshes exceeds the
/// smallest rebuild that the threads build. A frame of another width rebuilds every mesh before the
/// compared frame. This protects the prepare pass of the plot tiles: a mesh built with other plot
/// rectangles, keys, or classes, or stored in the wrong cache, changes the compared triangles.
#[test]
fn three_mesh_threads_draw_the_frame_of_one_thread() {
    let mut config = demo::configuration().unwrap();
    config.samples_per_pair = 1500;
    let domain = XRayDomain::new(config).unwrap();
    let mut model = MeasuresEvaluator {
        evaluator: demo::measures,
    };
    let control = JobControl::new(30.0).unwrap();
    let result = compute_projections(&domain, &mut model, 3, &control).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    let mut app = XRayApp::new(session, demo::registry().unwrap(), 0);
    // Both compared frames follow the same two frames, so only the thread count differs.
    frame(&mut app, 1280.0);
    frame(&mut app, 1200.0);
    let serial = frame(&mut app, 1280.0);
    app.set_mesh_workers(WorkerCount::new(3).unwrap());
    frame(&mut app, 1200.0);
    let parallel = frame(&mut app, 1280.0);
    assert!(
        serial
            .iter()
            .map(|(_, mesh)| mesh.vertices.len())
            .sum::<usize>()
            > 4500 * 4
    );
    assert_eq!(serial.len(), parallel.len());
    assert!(
        serial == parallel,
        "the frames of one and three mesh threads differ"
    );
}
