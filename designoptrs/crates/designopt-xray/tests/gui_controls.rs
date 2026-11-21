//! Check the controls of the native X-Ray window with real egui frames and pointer input, without a window.
//! Each control edits the domain records. A rejected edit leaves every record unchanged, and input
//! edits leave the samples historical until Update Plot.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "gui")]

use designopt_xray::gui::egui::{self, Event, PointerButton, Pos2, Rect, Vec2};
use designopt_xray::gui::{
    Edit, Script, Tab, XRayApp, axis_ticks, exact_text, label_parts, move_range_handle,
    projection_grid,
};
use designopt_xray::{
    JobControl, MeasuresEvaluator, XRayDomain, XRaySession, compute_projections, demo,
};

/// Build an application whose samples describe its current inputs.
fn app_with_current_samples() -> XRayApp {
    let mut config = demo::configuration().unwrap();
    config.samples_per_pair = 16;
    let domain = XRayDomain::new(config).unwrap();
    let mut model = MeasuresEvaluator {
        evaluator: demo::measures,
    };
    let control = JobControl::new(30.0).unwrap();
    let result = compute_projections(&domain, &mut model, 3, &control).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    XRayApp::new(session, demo::registry().unwrap(), 0)
}

/// Run one frame with the given input events in a context that keeps its state between frames.
fn frame(app: &mut XRayApp, context: &egui::Context, events: Vec<Event>) {
    sized_frame(app, context, Vec2::new(1400.0, 1000.0), events);
}

/// Run one frame of a window with the given size, in GUI points, and the given input events.
fn sized_frame(app: &mut XRayApp, context: &egui::Context, size: Vec2, events: Vec<Event>) {
    let input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
        events,
        ..Default::default()
    };
    let _ = context.run(input, |ctx| app.ui(ctx));
}

/// Press the left button at `from`, move to `to`, and release, as a user does.
fn drag(app: &mut XRayApp, context: &egui::Context, from: Pos2, to: Pos2) {
    let button = |pos, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Default::default(),
    };
    frame(app, context, vec![Event::PointerMoved(from)]);
    frame(app, context, vec![button(from, true)]);
    frame(app, context, vec![Event::PointerMoved(to)]);
    frame(app, context, vec![Event::PointerMoved(to)]);
    frame(app, context, vec![button(to, false)]);
    frame(app, context, vec![]);
}

/// Moving the lower handle leaves the upper bound and the upper handle in place.
/// This protects against sliders whose range depends on the other bound: the track then changes, so
/// the other handle moves on the screen although its value did not change.
#[test]
fn moving_the_lower_slider_handle_does_not_move_the_upper_handle() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let before = app.session.domain.config().variables[0].clone();
    let handles = app.slider_handles(0).unwrap();
    let rect = app.slider_rect(0).unwrap();
    let start = Pos2::new(handles[0], rect.top() + 10.0);
    let end = start + Vec2::new(-20.0, 0.0);
    drag(&mut app, &context, start, end);
    let after = app.session.domain.config().variables[0].clone();
    assert!(after.box_lower < before.box_lower);
    assert_eq!(after.box_upper, before.box_upper);
    assert_eq!((after.lower, after.upper), (before.lower, before.upper));
    let moved = app.slider_handles(0).unwrap();
    assert!(moved[0] < handles[0]);
    assert_eq!(moved[1], handles[1]);
    assert!(!app.session.projections_current());
    assert!(app.freshness_text().contains("Press Update Plot"));
}

/// One slider drag is one undo step, Undo restores the earlier box, and Redo applies the drag again.
/// This protects against an undo history with one step per frame of a drag, which would make Undo
/// appear to do nothing, also when the drag pauses for frames without a move, and against an Undo
/// that leaves the samples marked as current.
#[test]
fn undo_reverses_one_drag_and_redo_applies_it_again() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let before = app.session.domain.config().variables[0].clone();
    let handles = app.slider_handles(0).unwrap();
    let rect = app.slider_rect(0).unwrap();
    let start = Pos2::new(handles[0], rect.top() + 10.0);
    let button = |pos, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Default::default(),
    };
    frame(&mut app, &context, vec![Event::PointerMoved(start)]);
    frame(&mut app, &context, vec![button(start, true)]);
    for step in 1..=4 {
        let to = start + Vec2::new(-8.0 * step as f32, 0.0);
        frame(&mut app, &context, vec![Event::PointerMoved(to)]);
        if step == 2 {
            // The pointer rests while the button stays down; repaints run frames without a move.
            for _ in 0..3 {
                frame(&mut app, &context, vec![]);
            }
        }
    }
    let end = start + Vec2::new(-32.0, 0.0);
    frame(&mut app, &context, vec![button(end, false)]);
    frame(&mut app, &context, vec![]);
    let dragged = app.session.domain.config().variables[0].clone();
    assert!(dragged.box_lower < before.box_lower);
    assert!(app.undo());
    assert_eq!(app.session.domain.config().variables[0], before);
    assert!(!app.session.projections_current());
    assert!(app.redo());
    assert_eq!(app.session.domain.config().variables[0], dragged);
    assert!(app.undo());
    assert!(!app.undo());
}

/// Visiting every tab, with a selected sample, keeps the width of the side panel on every tab.
/// This protects against tab content wider than the panel: the resizable panel then grows, so the
/// plots and every slider move on the screen without a user action. The plots stand right of the
/// panel, so a plot that keeps its place on each tab, within half a point, shows that the panel
/// kept its width there.
#[test]
fn visiting_every_tab_keeps_the_side_panel_width() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    frame(&mut app, &context, vec![]);
    let width = app.slider_rect(0).unwrap().width();
    let plot = app.plot_rect(0).unwrap();
    app.set_tab(Tab::ValuesFromPlot);
    frame(&mut app, &context, vec![]);
    click(&mut app, &context, plot.center());
    assert!(app.session.selected().is_some());
    for tab in [
        Tab::ValuesFromPlot,
        Tab::SystemParameters,
        Tab::QuantitiesOfInterest,
        Tab::PostProcessing,
        Tab::Settings,
        Tab::DesignVariable,
    ] {
        app.set_tab(tab);
        frame(&mut app, &context, vec![]);
        frame(&mut app, &context, vec![]);
        // Half a point is below what the eye sees; a grown panel moves the plots by more.
        let moved = app.plot_rect(0).unwrap().min - plot.min;
        assert!(
            moved.length() < 0.5,
            "tab {tab:?} moved the plots by {moved:?}"
        );
    }
    assert_eq!(app.slider_rect(0).unwrap().width(), width);
}

/// Frames without input keep every plot in place, with the inputs shown or hidden and in both plot sizes.
/// This protects against a layout feedback loop: a control whose presence depends on the plot size
/// can change the panel height, which changes the plot size again, so the plots flicker.
#[test]
fn frames_without_input_keep_the_plots_in_place() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    for (hidden, larger) in [(false, false), (true, false), (true, true), (false, true)] {
        app.set_inputs_hidden(hidden);
        app.set_larger_plots(larger);
        frame(&mut app, &context, vec![]);
        frame(&mut app, &context, vec![]);
        let first = app.plot_rect(0).unwrap();
        for _ in 0..4 {
            frame(&mut app, &context, vec![]);
            assert_eq!(
                app.plot_rect(0).unwrap(),
                first,
                "inputs hidden {hidden}, larger {larger}"
            );
        }
    }
}

/// Press and release the left button at one point.
fn click(app: &mut XRayApp, context: &egui::Context, at: Pos2) {
    drag(app, context, at, at);
}

/// Select the whole text of the focused field and type a replacement.
fn replace_field_text(app: &mut XRayApp, context: &egui::Context, text: &str) {
    let select_all = Event::Key {
        key: egui::Key::A,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::COMMAND,
    };
    frame(app, context, vec![select_all]);
    frame(app, context, vec![Event::Text(text.to_owned())]);
    frame(app, context, vec![]);
}

/// Return a point on the box upper or box lower field of the first variable, which lie above its slider.
fn box_field_position(app: &XRayApp, upper: bool) -> Pos2 {
    let rect = app.slider_rect(0).unwrap();
    let fraction = if upper { 0.625 } else { 0.375 };
    Pos2::new(rect.left() + fraction * rect.width(), rect.top() - 14.0)
}

/// Text typed into one field applies when the user clicks a field that draws earlier in the frame.
/// This protects against losing a value, because the earlier field takes the focus before the typed
/// field draws.
#[test]
fn typed_text_applies_when_the_focus_moves_to_an_earlier_field() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let at = box_field_position(&app, true);
    click(&mut app, &context, at);
    replace_field_text(&mut app, &context, "0.5");
    let at = box_field_position(&app, false);
    click(&mut app, &context, at);
    frame(&mut app, &context, vec![]);
    assert_eq!(app.session.domain.config().variables[0].box_upper, 0.5);
}

/// Text typed into one field applies when the user changes the tab.
/// This protects against a pending edit that later writes to another session.
#[test]
fn typed_text_applies_when_the_tab_changes() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let at = box_field_position(&app, true);
    click(&mut app, &context, at);
    replace_field_text(&mut app, &context, "0.5");
    assert_eq!(app.session.domain.config().variables[0].box_upper, 0.3);
    app.set_tab(Tab::PostProcessing);
    frame(&mut app, &context, vec![]);
    frame(&mut app, &context, vec![]);
    assert_eq!(app.session.domain.config().variables[0].box_upper, 0.5);
}

/// Text and Enter that arrive in one frame apply the new text, and a job evaluates a typed value.
/// This protects against committing the text of the previous frame and against a job that uses an
/// older value than the field shows.
#[test]
fn typed_text_reaches_the_domain_with_enter_and_before_a_job() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let at = box_field_position(&app, true);
    click(&mut app, &context, at);
    replace_field_text(&mut app, &context, "0.5");
    let enter = Event::Key {
        key: egui::Key::Enter,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Default::default(),
    };
    frame(&mut app, &context, vec![Event::Text("5".to_owned()), enter]);
    frame(&mut app, &context, vec![]);
    assert_eq!(app.session.domain.config().variables[0].box_upper, 0.55);

    let at = box_field_position(&app, true);
    click(&mut app, &context, at);
    replace_field_text(&mut app, &context, "0.6");
    app.refresh().unwrap();
    assert_eq!(app.session.domain.config().variables[0].box_upper, 0.6);
    app.cancel();
}

/// A typed value that the domain rejects stops the job that the same frame requested.
/// This protects against a job on an older value, with the rejection hidden by its status.
#[test]
fn rejected_typed_value_stops_the_requested_job() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let at = box_field_position(&app, true);
    click(&mut app, &context, at);
    replace_field_text(&mut app, &context, "not a number");
    assert!(app.refresh().is_err());
    assert!(!app.is_busy());
    assert_eq!(app.session.domain.config().variables[0].box_upper, 0.3);
}

/// The status field and the commands share one vertical center and stay inside the window.
/// This protects against controls that an automatic row layout moves past the lower window edge.
#[test]
fn status_row_controls_are_centered_inside_the_window() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let rects = app.status_row_rects();
    assert_eq!(rects.len(), 4);
    let center = rects[0].center().y;
    for rect in rects {
        assert!(rect.top() > 900.0 && rect.bottom() < 1000.0, "{rect:?}");
        assert!((rect.center().y - center).abs() < 0.5, "{rect:?}");
    }
}

/// Selection refuses samples that do not describe the current inputs, says so, and works after an update.
/// This protects against showing values of a sample that the current box and inputs did not produce.
#[test]
fn selection_requires_current_samples_and_reports_a_refusal() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    app.set_tab(Tab::ValuesFromPlot);
    frame(&mut app, &context, vec![]);
    let variable = app.session.domain.config().variables[0].clone();
    app.apply_edit(Edit::BoxInterval {
        variable: 0,
        lower: variable.box_lower - 0.1,
        upper: variable.box_upper,
    });
    frame(&mut app, &context, vec![]);
    let center = app.plot_rect(0).unwrap().center();
    click(&mut app, &context, center);
    assert!(app.session.selected().is_none());
    assert!(
        app.status_text()
            .starts_with("Warning: Selection unavailable")
    );

    app.refresh().unwrap();
    while app.is_busy() {
        app.poll_jobs();
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    app.poll_jobs();
    frame(&mut app, &context, vec![]);
    let center = app.plot_rect(0).unwrap().center();
    click(&mut app, &context, center);
    assert!(app.session.selected().is_some());
}

/// An edit with an index outside its records reports an error and changes nothing.
/// This protects against a panic from the public edit function.
#[test]
fn edit_with_an_unknown_record_reports_an_error() {
    let mut app = app_with_current_samples();
    let revision = app.session.domain.revision();
    for edit in [
        Edit::BoxInterval {
            variable: usize::MAX,
            lower: 0.0,
            upper: 0.1,
        },
        Edit::Parameter {
            parameter: 99,
            text: "1".into(),
        },
        Edit::Active {
            quantity: 99,
            active: false,
        },
        Edit::Color {
            physical: true,
            quantity: 0,
            color: [0, 0, 0],
        },
    ] {
        app.apply_edit(edit);
        assert!(app.status_text().starts_with("Error: Invalid Input"));
    }
    assert_eq!(app.session.domain.revision(), revision);
}

/// A handle stops at the other handle and at the limit on its side, so the interval stays ordered.
/// This protects against an interval with a lower bound above its upper bound.
#[test]
fn range_handles_stop_at_each_other_and_at_the_limits() {
    let limits = [0.0, 10.0];
    assert_eq!(
        move_range_handle(limits, [4.0, 6.0], false, 9.0),
        [6.0, 6.0]
    );
    assert_eq!(move_range_handle(limits, [4.0, 6.0], true, 1.0), [4.0, 4.0]);
    assert_eq!(
        move_range_handle(limits, [4.0, 6.0], false, -5.0),
        [0.0, 6.0]
    );
    assert_eq!(
        move_range_handle(limits, [4.0, 6.0], true, 50.0),
        [4.0, 10.0]
    );
}

/// A press near a bound line drags it outside the Values tab, and selects a sample on that tab.
/// This protects against one gesture having two meanings, and against a selection that moves a bound.
#[test]
fn a_press_on_a_projection_drags_a_bound_or_selects_a_sample_by_tab() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let plot = app.plot_rect(0).unwrap();
    let before = app.session.domain.config().variables.clone();
    let pair = app.session.projection_result().unwrap().projections[0].pair;
    let x_variable = &before[pair[0]];
    let fraction =
        ((x_variable.box_lower - x_variable.lower) / (x_variable.upper - x_variable.lower)) as f32;
    let line = Pos2::new(plot.left() + fraction * plot.width(), plot.center().y);

    app.set_tab(Tab::ValuesFromPlot);
    assert_eq!(app.tab(), Tab::ValuesFromPlot);
    frame(&mut app, &context, vec![]);
    drag(&mut app, &context, line, line);
    assert!(app.session.selected().is_some());
    assert_eq!(
        app.session.domain.config().variables[pair[0]],
        before[pair[0]]
    );
    let rows = app.selected_rows();
    assert_ne!(rows[0].1, "N/A");
    assert!(rows.iter().any(|(label, _)| label == "Model response:"));
    assert!(
        rows.iter()
            .any(|(label, _)| label == "Physical feasibility:")
    );

    app.set_tab(Tab::DesignVariable);
    frame(&mut app, &context, vec![]);
    let plot = app.plot_rect(0).unwrap();
    let line = Pos2::new(plot.left() + fraction * plot.width(), plot.center().y);
    drag(&mut app, &context, line, line + Vec2::new(15.0, 0.0));
    let moved = &app.session.domain.config().variables[pair[0]];
    assert!(moved.box_lower > before[pair[0]].box_lower);
    assert_eq!(moved.box_upper, before[pair[0]].box_upper);
}

/// Return the press or release event of the primary pointer button at `pos`.
fn primary_button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Default::default(),
    }
}

/// Return the screen position of the box lower line on the horizontal axis of projection 0, at
/// the plot middle, with the variable of that axis.
fn lower_line_of_first_plot(app: &XRayApp) -> (Pos2, usize) {
    let plot = app.plot_rect(0).unwrap();
    let variable = app.session.projection_result().unwrap().projections[0].pair[0];
    let v = &app.session.domain.config().variables[variable];
    let fraction = ((v.box_lower - v.lower) / (v.upper - v.lower)) as f32;
    (
        Pos2::new(plot.left() + fraction * plot.width(), plot.center().y),
        variable,
    )
}

/// A press on a box line grabs it. The line follows a move of 3 points, which is less than the
/// 6-point click distance of egui, and the range slider of that frame already shows the new bound.
/// This protects against a line that waits for 6 points and then jumps, and against controls that
/// show the bound one pointer move behind the plot drag.
#[test]
fn a_box_line_follows_a_small_move_in_the_same_frame() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let (line, variable) = lower_line_of_first_plot(&app);
    let before = app.session.domain.config().variables[variable].box_lower;
    let handle = app.slider_handles(variable).unwrap()[0];
    frame(&mut app, &context, vec![Event::PointerMoved(line)]);
    frame(&mut app, &context, vec![primary_button(line, true)]);
    frame(
        &mut app,
        &context,
        vec![Event::PointerMoved(line + Vec2::new(3.0, 0.0))],
    );
    assert!(app.session.domain.config().variables[variable].box_lower > before);
    assert!(app.slider_handles(variable).unwrap()[0] > handle);
}

/// A narrower window moves and resizes the plots during a line drag. The line keeps following the
/// pointer: one frame after the layout change, without a further move, the frame draws the line
/// under the pointer, within half a point.
/// This protects against a drag that ends, or that loses its grab, when the plots move under it.
#[test]
fn a_box_line_keeps_following_the_pointer_when_the_plots_move() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let (line, _) = lower_line_of_first_plot(&app);
    frame(&mut app, &context, vec![Event::PointerMoved(line)]);
    frame(&mut app, &context, vec![primary_button(line, true)]);
    frame(
        &mut app,
        &context,
        vec![Event::PointerMoved(line + Vec2::new(3.0, 0.0))],
    );
    let narrower = Vec2::new(1300.0, 1000.0);
    let pointer = line + Vec2::new(20.0, 0.0);
    sized_frame(
        &mut app,
        &context,
        narrower,
        vec![Event::PointerMoved(pointer)],
    );
    sized_frame(&mut app, &context, narrower, vec![]);
    let (drawn, _) = lower_line_of_first_plot(&app);
    assert!(
        (drawn.x - pointer.x).abs() < 0.5,
        "line at {drawn:?}, pointer at {pointer:?}"
    );
}

/// Larger plots show the chosen number of plots per row, also more than the automatic count, at
/// which two whole rows fill the visible height.
/// This protects against a per-row control that can only lower the automatic count of Larger plots.
#[test]
fn larger_plots_show_the_chosen_plots_per_row() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    app.set_larger_plots(true);
    frame(&mut app, &context, vec![]);
    let top = |app: &XRayApp, index: usize| app.plot_rect(index).unwrap().top();
    assert!(
        top(&app, 1) > top(&app, 0),
        "this window holds one automatic plot per row"
    );
    app.set_larger_plots_per_row(Some(2));
    frame(&mut app, &context, vec![]);
    assert_eq!(top(&app, 1), top(&app, 0));
    assert!(top(&app, 2) > top(&app, 0));
}

/// The first edit after an update shows the notice that the samples are historical. Every plot
/// keeps its area in that frame and later.
/// This protects against a notice line that changes the height left for the plot grid, which makes
/// every plot jump at the first edit after an update.
#[test]
fn the_first_edit_after_an_update_keeps_every_plot_area() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    frame(&mut app, &context, vec![]);
    let count = app.session.projection_result().unwrap().projections.len();
    let before: Vec<Option<Rect>> = (0..count).map(|i| app.plot_rect(i)).collect();
    let v = app.session.domain.config().variables[0].clone();
    app.apply_edit(Edit::BoxInterval {
        variable: 0,
        lower: v.box_lower + 0.1 * (v.box_upper - v.box_lower),
        upper: v.box_upper,
    });
    assert!(!app.session.projections_current());
    frame(&mut app, &context, vec![]);
    frame(&mut app, &context, vec![]);
    let after: Vec<Option<Rect>> = (0..count).map(|i| app.plot_rect(i)).collect();
    assert_eq!(after, before);
}

/// A press and release near a box line, without a move, leaves the bound and the samples current.
/// This protects against a grab that moves the line to the pointer, which would change the bound by
/// up to the grab distance and make the samples historical.
#[test]
fn a_press_on_a_box_line_without_a_move_changes_nothing() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let (line, variable) = lower_line_of_first_plot(&app);
    let before = app.session.domain.config().variables[variable].clone();
    let near = line + Vec2::new(4.0, 0.0);
    drag(&mut app, &context, near, near);
    assert_eq!(app.session.domain.config().variables[variable], before);
    assert!(app.session.projections_current());
}

/// A click on a box line, followed at once by a press and a move away from that line, leaves the
/// bound of that line unchanged.
/// This protects against a released grab that the next press continues: the old line would then
/// follow a pointer that never pressed it.
#[test]
fn a_new_press_does_not_continue_a_released_line_grab() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let (line, variable) = lower_line_of_first_plot(&app);
    let before = app.session.domain.config().variables[variable].box_lower;
    let away = line + Vec2::new(40.0, 0.0);
    frame(&mut app, &context, vec![Event::PointerMoved(line)]);
    frame(&mut app, &context, vec![primary_button(line, true)]);
    frame(&mut app, &context, vec![primary_button(line, false)]);
    frame(&mut app, &context, vec![primary_button(away, true)]);
    frame(
        &mut app,
        &context,
        vec![Event::PointerMoved(away + Vec2::new(5.0, 0.0))],
    );
    frame(&mut app, &context, vec![primary_button(away, false)]);
    assert_eq!(
        app.session.domain.config().variables[variable].box_lower,
        before
    );
}

/// A press on a range-slider handle grabs it, so the handle follows a move of 3 points, which is
/// less than the 6-point click distance of egui.
/// This protects against a slider handle that waits for 6 points and then jumps.
#[test]
fn a_slider_handle_follows_a_small_move() {
    let mut app = app_with_current_samples();
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    let before = app.session.domain.config().variables[0].box_lower;
    let handles = app.slider_handles(0).unwrap();
    let start = Pos2::new(handles[0], app.slider_rect(0).unwrap().top() + 10.0);
    frame(&mut app, &context, vec![Event::PointerMoved(start)]);
    frame(&mut app, &context, vec![primary_button(start, true)]);
    frame(
        &mut app,
        &context,
        vec![Event::PointerMoved(start - Vec2::new(3.0, 0.0))],
    );
    assert!(app.session.domain.config().variables[0].box_lower < before);
}

/// A box bound outside its interval moves to the nearest end and reports a warning.
/// This protects against a typed value that the box silently ignores or stores unclipped.
#[test]
fn box_field_clips_and_warns() {
    let mut app = app_with_current_samples();
    let upper = app.session.domain.config().variables[0].box_upper;
    app.apply_edit(Edit::BoxBound {
        variable: 0,
        upper: false,
        text: (upper + 100.0).to_string(),
    });
    assert_eq!(app.session.domain.config().variables[0].box_lower, upper);
    assert!(app.status_text().starts_with("Warning: Input adjusted"));
}

/// A narrower design space keeps the box inside it, and a crossing bound keeps the accepted value.
/// This protects against a box outside its space and against an empty interval.
#[test]
fn space_field_moves_an_excluded_box_bound_and_rejects_a_crossing_value() {
    let mut app = app_with_current_samples();
    let variable = app.session.domain.config().variables[0].clone();
    let middle = (variable.box_lower + variable.box_upper) / 2.0;
    app.apply_edit(Edit::SpaceBound {
        variable: 0,
        upper: true,
        text: middle.to_string(),
    });
    let edited = app.session.domain.config().variables[0].clone();
    assert_eq!(edited.upper, middle);
    assert_eq!(edited.box_upper, middle);
    assert_eq!(edited.box_lower, variable.box_lower);
    app.apply_edit(Edit::SpaceBound {
        variable: 0,
        upper: true,
        text: (variable.lower - 1.0).to_string(),
    });
    assert_eq!(app.session.domain.config().variables[0].upper, middle);
    assert!(app.status_text().starts_with("Error: Invalid Input"));
}

/// Invalid text changes nothing, and equal text keeps current samples current.
/// A field reports a finished edit also when it only loses the focus. Such a report must not mark the
/// samples as historical.
#[test]
fn rejected_and_unchanged_text_leave_the_samples_current() {
    let mut app = app_with_current_samples();
    let variable = app.session.domain.config().variables[0].clone();
    for text in ["not a number", "nan", "inf"] {
        app.apply_edit(Edit::BoxBound {
            variable: 0,
            upper: false,
            text: text.into(),
        });
        assert_eq!(
            app.session.domain.config().variables[0].box_lower,
            variable.box_lower
        );
        assert!(app.last_error().is_some());
    }
    assert!(app.session.projections_current());
    let revision = app.session.domain.revision();
    app.apply_edit(Edit::BoxBound {
        variable: 0,
        upper: false,
        text: exact_text(variable.box_lower),
    });
    let samples = app.session.domain.config().samples_per_pair.to_string();
    app.apply_edit(Edit::Samples(samples));
    assert_eq!(app.session.domain.revision(), revision);
    assert!(app.session.projections_current());
}

/// A violation color changes the display only, so current samples stay current.
/// This protects against a color edit that forces a new model evaluation.
#[test]
fn color_edit_keeps_the_samples_current() {
    let mut app = app_with_current_samples();
    app.apply_edit(Edit::Color {
        physical: false,
        quantity: 0,
        color: [1, 2, 3],
    });
    assert_eq!(
        app.session.domain.config().quantities[0].violation_color,
        [1, 2, 3]
    );
    assert!(app.session.projections_current());
}

/// Field text round-trips exactly and does not show noise digits.
/// This protects against a field that rounds a bound.
#[test]
fn exact_text_round_trips_without_noise_digits() {
    assert_eq!(exact_text(0.15), "0.15");
    assert_eq!(exact_text(250000.0), "250000");
    assert_eq!(exact_text(f64::NEG_INFINITY), "-Inf");
    for value in [0.1 + 0.2, 1e300, 1e-300, -3.25] {
        assert_eq!(exact_text(value).parse::<f64>().unwrap(), value);
    }
}

/// Axis ticks lie inside the interval, and a large interval shares one power of ten.
/// This protects against ticks outside the plot and against labels that read differently from the data.
#[test]
fn axis_ticks_stay_inside_the_interval_and_share_a_power_of_ten() {
    let ticks = axis_ticks(0.0, 1e6, 5);
    assert_eq!(ticks.exponent, 6);
    assert_eq!(ticks.labels.first().unwrap(), "0.0");
    assert_eq!(ticks.labels.last().unwrap(), "1.0");
    let ticks = axis_ticks(1500.0, 2500.0, 5);
    assert_eq!(ticks.exponent, 0);
    assert!(ticks.values.iter().all(|v| (1500.0..=2500.0).contains(v)));
    assert_eq!(ticks.values.len(), ticks.labels.len());
    // These valid intervals produce an overflowing endpoint and a zero step.
    assert!(axis_ticks(0.0, f64::MAX, 5).values.len() <= 7);
    assert!(axis_ticks(0.0, 1e-323, 5).values.len() <= 7);
}

/// Marks render for short scripts, an index after a one-letter name renders as a subscript, and a
/// separating underscore stays literal.
/// This protects against labels that lose a character, read `energy` with a subscript `b`, or turn
/// a unit such as `m2` into a subscript.
#[test]
fn labels_render_scripts_only_where_they_read_as_scripts() {
    assert_eq!(
        label_parts("d_{1c} [m]"),
        vec![
            ("d".to_owned(), Script::Normal),
            ("1c".to_owned(), Script::Subscript),
            (" [m]".to_owned(), Script::Normal),
        ]
    );
    assert_eq!(
        label_parts("a [m/s^2]")[1],
        ("2".to_owned(), Script::Superscript)
    );
    assert_eq!(label_parts("x_1^2").len(), 3);
    assert_eq!(
        label_parts("v0 [m/s]"),
        vec![
            ("v".to_owned(), Script::Normal),
            ("0".to_owned(), Script::Subscript),
            (" [m/s]".to_owned(), Script::Normal),
        ]
    );
    for literal in [
        "energy_balance",
        "a_",
        "_b",
        "c_{open",
        "a_b_c",
        "a_b^c_d",
        "x10y",
        "x123",
        "A [m2]",
    ] {
        assert_eq!(
            label_parts(literal),
            vec![(literal.to_owned(), Script::Normal)]
        );
    }
}

/// The grid uses at most the requested columns, fills the panel height when every tile fits, and
/// otherwise scrolls with usable tiles. It never drops a tile.
/// This protects against unreadably small plots in a narrow window, and against small plots that
/// leave most of a tall panel empty.
#[test]
fn projection_grid_follows_the_request_and_the_panel_size() {
    let grid = |width: f32, columns: usize, tiles: usize| {
        projection_grid(Vec2::new(width, 900.0), columns, tiles).unwrap()
    };
    let fitted = grid(1200.0, 4, 11);
    assert_eq!(fitted.columns, 4);
    assert!(fitted.tile * 3.0 <= 900.0 && fitted.tile >= 290.0);
    assert_eq!(grid(500.0, 4, 11).columns, 2);
    assert_eq!(grid(1200.0, 4, 2).columns, 2);
    assert_eq!(grid(100.0, 4, 11).columns, 1);
    assert!(projection_grid(Vec2::new(0.0, 900.0), 4, 11).is_err());
}

/// The status row reports the source mode: a stored source has a row count and no model.
/// This protects against a stored source that shows the labels of a model.
#[test]
fn stored_source_uses_stored_labels() {
    use designopt_xray::{StoredDataOptions, XRaySampleData, compute_stored_projections};
    use ndarray::array;
    let data = XRaySampleData::new(
        array![[0.0, 0.0], [1.0, 1.0], [0.5, 0.25]].view(),
        array![[0.5], [2.0], [0.25]].view(),
        None,
        vec![],
        vec![],
    )
    .unwrap();
    let domain = XRayDomain::from_stored_data(data, &StoredDataOptions::default()).unwrap();
    let control = JobControl::new(30.0).unwrap();
    let result = compute_stored_projections(&domain, 0, &control).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    let registry = designopt_xray::EvaluatorRegistry::default();
    let mut app = XRayApp::new(session, registry, 0);
    let context = egui::Context::default();
    frame(&mut app, &context, vec![]);
    assert!(
        app.selected_rows()
            .iter()
            .any(|(label, _)| label == "Stored response:")
    );
    assert!(app.last_error().is_none());
}

/// With the reuse option, Update Plot after a box-bound edit of one variable keeps the shown
/// projections that show this variable and names them in the status. Without the option, the same
/// edit draws every pair again. This protects the default and the explicit choice of the reuse.
#[test]
fn update_plot_keeps_unchanged_projections_only_with_the_option() {
    let wait = |app: &mut XRayApp| {
        while app.is_busy() {
            app.poll_jobs();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        app.poll_jobs();
    };
    let box_edit = |app: &mut XRayApp| {
        let variable = app.session.domain.config().variables[0].clone();
        app.apply_edit(Edit::BoxInterval {
            variable: 0,
            lower: variable.box_lower - 0.1,
            upper: variable.box_upper,
        });
    };
    let mut app = app_with_current_samples();
    box_edit(&mut app);
    app.refresh().unwrap();
    wait(&mut app);
    assert!(app.session.projections_current());
    assert!(app.session.projection_result().unwrap().reused.is_none());

    let mut app = app_with_current_samples();
    app.set_reuse_unchanged_projections(true);
    let shown = app.session.projection_result().unwrap().projections[0]
        .arrays()
        .samples
        .clone();
    box_edit(&mut app);
    app.refresh().unwrap();
    wait(&mut app);
    assert!(app.session.projections_current());
    assert!(app.status_text().contains("kept their earlier samples"));
    let result = app.session.projection_result().unwrap();
    assert_eq!(result.reused.as_ref().unwrap().copied_pairs(), 2);
    assert!(std::sync::Arc::ptr_eq(
        &result.projections[0].arrays().samples,
        &shown
    ));
}

/// With the relabel option, Update Plot after a limit edit keeps the shown samples and calls no
/// model, and a later bound edit still draws new samples. Without the option, the same limit edit
/// draws new samples. This protects the default and the explicit choice of the faster relabel.
#[test]
fn update_plot_relabels_after_a_limit_edit_only_with_the_option() {
    let wait = |app: &mut XRayApp| {
        while app.is_busy() {
            app.poll_jobs();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        app.poll_jobs();
    };
    let limit_edit = |app: &mut XRayApp| {
        app.apply_edit(Edit::Limit {
            physical: false,
            quantity: 0,
            upper: true,
            text: "0.5".into(),
        });
    };
    let mut app = app_with_current_samples();
    let shown = app.session.projection_result().unwrap().projections[0]
        .arrays()
        .samples
        .clone();
    limit_edit(&mut app);
    app.refresh().unwrap();
    wait(&mut app);
    assert!(app.session.projections_current());
    assert!(app.status_text().starts_with("Plot updated"));
    assert_ne!(
        app.session.projection_result().unwrap().projections[0]
            .arrays()
            .samples,
        shown
    );

    let mut app = app_with_current_samples();
    app.set_relabel_retained_samples(true);
    let shown = app.session.projection_result().unwrap().projections[0]
        .arrays()
        .samples
        .clone();
    limit_edit(&mut app);
    app.refresh().unwrap();
    wait(&mut app);
    assert!(app.session.projections_current());
    assert!(app.status_text().starts_with("Plot relabeled"));
    let result = app.session.projection_result().unwrap();
    assert!(result.relabel.is_some());
    assert!(std::sync::Arc::ptr_eq(
        &result.projections[0].arrays().samples,
        &shown
    ));

    let variable = app.session.domain.config().variables[0].clone();
    app.apply_edit(Edit::BoxInterval {
        variable: 0,
        lower: variable.box_lower - 0.1,
        upper: variable.box_upper,
    });
    app.refresh().unwrap();
    wait(&mut app);
    assert!(app.status_text().starts_with("Plot updated"));
    assert!(app.session.projection_result().unwrap().relabel.is_none());
}

/// Remove a temporary folder when a test ends, also after a failed assertion.
struct TemporaryFolder(std::path::PathBuf);

impl Drop for TemporaryFolder {
    /// Delete the folder and everything in it.
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Save writes one SVG per projection, the results table, and the session to a new folder on a
/// separate thread, and the status field reports completion after the thread ends. This protects
/// the content and the outcome signal of a save from the window.
#[test]
fn save_writes_the_bundle_on_a_separate_thread_and_reports_completion() {
    let folder = TemporaryFolder(
        std::env::temp_dir().join(format!("designopt-xray-save-{}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&folder.0);
    let mut app = app_with_current_samples();
    app.set_save_root(folder.0.display().to_string());
    app.save().unwrap();
    while app.is_saving() {
        app.poll_jobs();
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(app.status_text().starts_with("Save completed: 5 files"));
    let saved: Vec<_> = std::fs::read_dir(&folder.0).unwrap().collect();
    assert_eq!(saved.len(), 1);
    let bundle = saved[0].as_ref().unwrap().path();
    assert_eq!(std::fs::read_dir(&bundle).unwrap().count(), 5);
    assert_eq!(
        std::fs::read(bundle.join("results.csv")).unwrap(),
        app.session.results_csv().unwrap()
    );
}

/// With `patch_relative_width` 0.1, a press 15 GUI points beside the box lower line grabs and moves it, because
/// the grab tolerance is 0.1 times the design-space length of the variable, here 0.1 times the plot width. Without
/// the option, the native tolerance of 6 GUI points misses the line, so the same drag changes no bound.
/// Fixture: the demo application with current samples; the option changes only the display options.
/// Regression: the configured hit tolerance is ignored.
#[test]
fn patch_relative_width_sets_the_bound_grab_tolerance() {
    for (width, grabs) in [(Some(0.1), true), (None, false)] {
        let mut app = app_with_current_samples();
        let mut config = app.session.domain.config().clone();
        config.display.patch_relative_width = width;
        app.session.domain.replace_config(config).unwrap();
        assert!(app.session.projections_current());
        let context = egui::Context::default();
        frame(&mut app, &context, vec![]);
        let (line, variable) = lower_line_of_first_plot(&app);
        let plot = app.plot_rect(0).unwrap();
        let distance = 15.0;
        assert!(distance > 6.0 && distance < 0.1 * plot.width());
        let before = app.session.domain.config().variables[variable].box_lower;
        let start = line - Vec2::new(distance, 0.0);
        drag(&mut app, &context, start, start - Vec2::new(10.0, 0.0));
        let after = app.session.domain.config().variables[variable].box_lower;
        assert_eq!(after < before, grabs, "{width:?}: {before} -> {after}");
    }
}
