//! Native egui controls and cached projection rendering. This module never calls Python.
//! Automated callers can render and tessellate frames without creating an operating-system window.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    EvaluatorRegistry, INFEASIBLE_COLOR, JobKind, JobResult, REJECTED_COLOR, Result, SampleLayer,
    VALID_COLOR, XRayConfig, XRayError, XRaySession, XRayWorker,
};
use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// Bounds on visible GUI work. Pagination retains every sample without silently subsampling plots.
#[derive(Debug, Clone)]
pub struct GuiRenderLimits {
    pub panels_per_page: usize,
}
impl Default for GuiRenderLimits {
    /// Show four complete panels per page, without a per-panel sample cap.
    fn default() -> Self {
        Self { panels_per_page: 4 }
    }
}

/// Actual headless paint output counts. Tessellation verifies the complete egui paint commands without a display.
#[derive(Debug, Clone)]
pub struct HeadlessRenderSummary {
    pub shapes: usize,
    pub primitives: usize,
    pub displayed_panels: usize,
    pub displayed_samples: usize,
    pub displayed_columns: usize,
}

/// One native monitor's physical desktop origin and size, independent of the GUI point scale.
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorGeometry {
    pub name: String,
    pub origin: [f32; 2],
    pub size: [f32; 2],
    pub is_primary: bool,
}

/// A resolved one-based monitor and a physical desktop position inside it.
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorPlacement {
    pub requested_monitor: usize,
    pub selected_monitor: usize,
    pub monitor_name: String,
    pub physical_position: [f32; 2],
}

/// Resolve a one-based ordinal in an already ordered monitor list; use the final monitor when the ordinal is too large.
/// Reject an empty list, zero ordinal, or nonfinite/nonpositive geometry. No display or window is accessed.
pub fn plan_monitor_placement(
    monitors: &[MonitorGeometry],
    requested_monitor: usize,
) -> Result<MonitorPlacement> {
    if requested_monitor == 0
        || monitors.is_empty()
        || monitors.iter().any(|m| {
            m.origin.iter().chain(&m.size).any(|v| !v.is_finite())
                || m.size.iter().any(|&v| v <= 0.0)
        })
    {
        return Err(XRayError::InvalidInput(
            "monitor placement requires a one-based ordinal and finite positive monitor geometry"
                .into(),
        ));
    }
    let selected_monitor = requested_monitor.min(monitors.len());
    let monitor = &monitors[selected_monitor - 1];
    Ok(MonitorPlacement {
        requested_monitor,
        selected_monitor,
        monitor_name: monitor.name.clone(),
        physical_position: [
            monitor.origin[0] + (monitor.size[0] * 0.05).min(64.0),
            monitor.origin[1] + (monitor.size[1] * 0.05).min(64.0),
        ],
    })
}

/// Choose a responsive projection column count without dropping panels or samples.
/// Each column needs 320 GUI points plus spacing. Return at least one column for a finite positive available width.
pub fn projection_column_count(
    available_width: f32,
    requested_columns: usize,
    panel_count: usize,
) -> Result<usize> {
    if !available_width.is_finite()
        || available_width <= 0.0
        || requested_columns == 0
        || panel_count == 0
    {
        return Err(XRayError::InvalidInput(
            "projection layout requires positive width, columns, and panel count".into(),
        ));
    }
    Ok(requested_columns
        .min(panel_count)
        .min(((available_width + 8.0) / 328.0).floor().max(1.0) as usize))
}

#[derive(Clone, Copy)]
struct DragFace {
    projection: usize,
    coordinate: usize,
    upper: bool,
}

/// Native application state. A single worker owns model jobs; cached drawing never evaluates the model.
pub struct XRayApp {
    pub session: XRaySession,
    pub render_limits: GuiRenderLimits,
    registry: EvaluatorRegistry,
    worker: XRayWorker,
    draft: XRayConfig,
    qoi_limits: BTreeMap<String, String>,
    sampling_options: String,
    seed: u64,
    sequence: u64,
    status: String,
    last_error: Option<String>,
    show_editor: bool,
    variable_page: usize,
    panel_page: usize,
    add_pair: [usize; 2],
    active_face: Option<DragFace>,
    export_path: String,
    input_path: String,
    diagnostic_path: String,
    displayed_panels: usize,
    displayed_samples: usize,
    displayed_columns: usize,
    native_window: bool,
    placed_monitor: Option<usize>,
    monitor_status: Option<String>,
}

impl XRayApp {
    /// Construct a dormant native application around an owned session and compiled evaluator registry.
    /// No window opens and no model runs. Call `refresh` or `run_native` to start model work.
    pub fn new(session: XRaySession, registry: EvaluatorRegistry, seed: u64) -> Self {
        let draft = session.domain.config().clone();
        let qoi_limits = limit_fields(&draft);
        let sampling_options = serde_json::to_string_pretty(&draft.projection_sampling.options)
            .unwrap_or_else(|_| "{}".into());
        let mut app = Self {
            session,
            registry,
            worker: XRayWorker::default(),
            draft,
            qoi_limits,
            sampling_options,
            seed,
            sequence: 0,
            status: "Ready for an update".into(),
            last_error: None,
            show_editor: false,
            variable_page: 0,
            panel_page: 0,
            add_pair: [0, 1],
            active_face: None,
            export_path: "xray-export".into(),
            input_path: String::new(),
            diagnostic_path: "optimization.xray.zip".into(),
            render_limits: GuiRenderLimits::default(),
            displayed_panels: 0,
            displayed_samples: 0,
            displayed_columns: 0,
            native_window: false,
            placed_monitor: None,
            monitor_status: None,
        };
        if let Err(error) = app.registry.bind_domain(&mut app.session.domain) {
            app.record_error(error);
        }
        app
    }
    /// Return the most recent recoverable error without changing retained evidence.
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }
    /// Return whether the worker still owns a model job, including pending cancellation.
    pub fn is_busy(&self) -> bool {
        self.worker.is_busy()
    }
    /// Start an independent copied projection calculation using the next deterministic native child seed.
    pub fn refresh(&mut self) -> Result<()> {
        self.start(JobKind::Projections)
    }
    /// Start native box SSO, or the trim of stored rows for a stored source.
    /// Its completed candidate commits only if all declared inputs still match.
    pub fn optimize(&mut self) -> Result<()> {
        self.start(JobKind::Optimization)
    }
    /// Request cooperative cancellation. Running evaluator calls remain active until they return.
    pub fn cancel(&self) {
        self.worker.cancel();
    }
    /// Poll once without waiting and commit only complete results with matching producing configuration.
    /// Recoverable failures retain earlier evidence and become available through `last_error`.
    pub fn poll_jobs(&mut self) {
        let Some(answer) = self.worker.poll() else {
            return;
        };
        let mut status = "Complete; samples are evidence, not a continuous-box certificate".into();
        let commit = answer.and_then(|answer| match answer {
            JobResult::Projections(result) => self.session.commit_projections(*result),
            JobResult::Optimization(result) => self.session.commit_optimization(*result),
            JobResult::StoredTrim(trim) => {
                status = format!(
                    "Stored rows trimmed: {} valid and {} other rows inside, {} passes, complete: {}. The box does not certify unobserved designs",
                    trim.result.number_valid_rows,
                    trim.result.number_other_rows,
                    trim.result.trimming_passes,
                    trim.result.trimming_complete,
                );
                self.session.commit_stored_trim(*trim)
            }
        });
        match commit {
            Ok(()) => {
                self.status = status;
                self.last_error = None;
                self.sync_draft();
            }
            Err(error) => self.record_error(error),
        }
    }
    /// Render controls and visible cached panels into an egui context without requiring a native frame.
    /// This polls worker completion but does not start model work unless a user activates a computation control.
    pub fn ui(&mut self, ctx: &egui::Context) {
        self.poll_jobs();
        self.displayed_panels = 0;
        self.displayed_samples = 0;
        self.displayed_columns = 0;
        if self.native_window && self.placed_monitor != Some(self.session.domain.config().monitor) {
            self.place_on_monitor(ctx);
        }
        if self.worker.is_busy() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        let busy = self.worker.is_busy();
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.cancel();
        }
        if !busy && !ctx.wants_keyboard_input() {
            if ctx.input(|i| i.key_pressed(egui::Key::U)) {
                let answer = self.refresh();
                self.handle(answer);
            }
            if ctx.input(|i| i.key_pressed(egui::Key::O)) {
                let answer = self.optimize();
                self.handle(answer);
            }
            if ctx.input(|i| i.key_pressed(egui::Key::E)) {
                self.show_editor = !self.show_editor;
            }
            if ctx.input(|i| i.key_pressed(egui::Key::S)) {
                let answer = self.save_bundle();
                self.handle(answer);
            }
        }
        egui::TopBottomPanel::top("xray-toolbar").show(ctx, |ui| self.toolbar(ui, busy));
        let busy = self.worker.is_busy();
        egui::SidePanel::left("xray-controls")
            .default_width(290.0)
            .resizable(true)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.side_panel(ui, busy));
            });
        egui::CentralPanel::default().show(ctx, |ui| self.projection_panels(ui));
        if self.show_editor {
            self.editor(ctx);
        }
    }
    /// Return whether the session shows stored observations instead of a model.
    fn is_stored(&self) -> bool {
        self.session.domain.config().sample_data.is_some()
    }
    /// Label of the rejected-response category: a stored row or a model result.
    fn rejected_label(&self) -> &'static str {
        if self.is_stored() {
            "Rejected row"
        } else {
            "Model rejected (+infinity)"
        }
    }
    /// Draw the commands, freshness, status, errors, and progress above the plots.
    fn toolbar(&mut self, ui: &mut egui::Ui, busy: bool) {
        ui.horizontal_wrapped(|ui| {
            ui.heading("DesignOpt · Box X-Ray");
            ui.add_enabled_ui(!busy, |ui| {
                if ui.button("Update Plot [U]").clicked() {
                    let answer = self.refresh();
                    self.handle(answer);
                }
                if ui.button("Optimize [O]").clicked() {
                    let answer = self.optimize();
                    self.handle(answer);
                }
                if ui.button("Edit [E]").clicked() {
                    self.show_editor = !self.show_editor;
                }
                if ui.button("Discard optimization").clicked() {
                    self.session.discard_optimization();
                }
            });
            if ui
                .add_enabled(busy, egui::Button::new("Cancel [Esc]"))
                .clicked()
            {
                self.cancel();
                self.status =
                    "Cancellation requested; waiting for the next cooperative check".into();
            }
            let current = self.session.projections_current();
            let freshness = if current {
                "Current samples"
            } else if self.session.projection_result().is_some() {
                "Historical samples — update required"
            } else {
                "No samples yet"
            };
            let color = if current {
                Color32::LIGHT_GREEN
            } else {
                Color32::YELLOW
            };
            ui.colored_label(color, freshness);
        });
        ui.label(&self.status);
        if let Ok(status) = self.session.projections_configuration_status()
            && status.producing_inputs_available
        {
            if status.provenance_verifiable {
                ui.small("Declared collaborator inputs can be compared.");
            } else {
                ui.small("Some model or sampler inputs are unverifiable.");
            }
        }
        if let Some(status) = &self.monitor_status {
            ui.small(status);
        }
        if let Some(error) = &self.last_error {
            ui.colored_label(Color32::LIGHT_RED, error);
        }
        if let Ok(Some(progress)) = self.worker.progress() {
            let predictor = progress.sampling.prediction_work.map_or_else(
                || "unavailable".into(),
                |work| format!("{} rows / {} batches", work.rows, work.batches),
            );
            ui.label(format!(
                "Evaluator {} rows · {} pairs · {} iterations · sampler {} calls / {} rows · predictor {} · {:.2} s. Deadline is cooperative.",
                progress.evaluated_rows,
                progress.completed_pairs,
                progress.completed_iterations,
                progress.sampling.calls,
                progress.sampling.returned_rows,
                predictor,
                progress.elapsed_seconds
            ));
        }
    }
    /// Draw the solution box controls, legend, selected design, and file commands.
    fn side_panel(&mut self, ui: &mut egui::Ui, busy: bool) {
        let stored = self.is_stored();
        ui.heading("Selected solution box");
        if let Some(data) = &self.session.domain.config().sample_data {
            ui.label(format!("Data points: {}", data.number_rows()));
        }
        ui.label("Move bounds, then update the plot.");
        ui.add_enabled_ui(!busy, |ui| self.box_controls(ui));
        let retained_config = match self.session.projection_result() {
            Some(result) => result
                .configuration
                .with_display_from(self.session.domain.config()),
            None => self.session.domain.config().clone(),
        };
        ui.separator();
        ui.label("Requirement colors for retained evidence");
        let valid_label = if retained_config.physical_quantities.is_empty() {
            "Good design"
        } else {
            "Valid design"
        };
        legend(ui, VALID_COLOR, valid_label);
        legend(ui, INFEASIBLE_COLOR, "Physically infeasible");
        legend(ui, REJECTED_COLOR, self.rejected_label());
        for q in &retained_config.quantities {
            let name = if q.display_name.is_empty() {
                &q.name
            } else {
                &q.display_name
            };
            let inactive = if q.active { "" } else { " [inactive]" };
            legend(
                ui,
                q.violation_color,
                &format!("{name}: {}{inactive}", q.violation_text),
            );
        }
        if let Some(result) = self.session.optimization_result() {
            ui.separator();
            ui.label(format!(
                "SSO: {:?}; {} rows; {} iterations; {:.3} s",
                result.termination_reason,
                result.evaluated_rows,
                result.n_iterations,
                result.elapsed_seconds
            ));
            ui.label(if self.session.optimization_current() {
                "Optimization inputs are current"
            } else {
                "Optimization evidence is historical"
            });
        }
        if let Some(selected) = self.session.selected() {
            ui.separator();
            ui.heading("Selected cached design");
            if !self.session.projections_current() {
                ui.colored_label(Color32::YELLOW, "Selection belongs to historical inputs");
            }
            ui.label(selected.response_summary(stored));
            for (v, value) in retained_config.variables.iter().zip(&selected.values) {
                ui.label(format!("{} = {value:.10}", v.label()));
            }
            for (q, value) in retained_config
                .quantities
                .iter()
                .zip(&selected.performance_deficit)
            {
                ui.label(format!("{} deficit = {value:.6}", q.name));
            }
            for (q, value) in retained_config
                .quantities
                .iter()
                .zip(&selected.performance_measure)
            {
                ui.label(format!("{} measure = {value:.6} {}", q.name, q.unit));
            }
        }
        self.file_controls(ui, busy);
    }
    /// Draw the export, open, and diagnostic archive controls.
    fn file_controls(&mut self, ui: &mut egui::Ui, busy: bool) {
        ui.separator();
        ui.heading("Files");
        ui.label("New export folder");
        ui.text_edit_singleline(&mut self.export_path);
        let can_save = !busy && self.session.projections_current();
        if ui
            .add_enabled(can_save, egui::Button::new("Save CSV + SVG + session [S]"))
            .clicked()
        {
            let answer = self.save_bundle();
            self.handle(answer);
        }
        ui.label("Workbook or session JSON path");
        ui.text_edit_singleline(&mut self.input_path);
        ui.add_enabled_ui(!busy, |ui| {
            if ui.button("Open configuration / session").clicked() {
                let answer = self.open_input();
                self.handle(answer);
            }
            if ui.button("Save configuration workbook").clicked() {
                let answer = crate::workbook::write_xray_workbook(
                    &self.input_path,
                    self.session.domain.config(),
                    &Default::default(),
                );
                self.handle(answer);
            }
        });
        ui.small("Rust models must be compiled and registered. A workbook supplies data, not executable model code.");
        ui.separator();
        ui.label("New optimization diagnostic archive");
        ui.text_edit_singleline(&mut self.diagnostic_path);
        let diagnostics_available = self
            .session
            .optimization_result()
            .is_some_and(|r| r.diagnostics.is_some());
        if ui
            .add_enabled(
                !busy && diagnostics_available,
                egui::Button::new("Save retained optimization diagnostics"),
            )
            .clicked()
        {
            match self.session.export_diagnostics(&self.diagnostic_path) {
                Ok(()) => {
                    self.status = format!(
                        "Saved retained native diagnostics to {}",
                        self.diagnostic_path
                    );
                }
                Err(error) => self.record_error(error),
            }
        }
        ui.small("Exact arrays preserve unavailable fields. The archive contains no executable evaluator or continuation state.");
    }
    /// Render and tessellate one offscreen frame. No window, graphics context, or operating-system figure is created.
    pub fn render_headless(&mut self, width: f32, height: f32) -> Result<HeadlessRenderSummary> {
        if !width.is_finite()
            || !height.is_finite()
            || width < 640.0
            || height < 480.0
            || width > 8192.0
            || height > 8192.0
        {
            return Err(XRayError::InvalidInput(
                "headless GUI dimensions must be finite and within 640×480 through 8192×8192"
                    .into(),
            ));
        }
        let context = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(width, height))),
            ..Default::default()
        };
        let output = context.run(input, |ctx| self.ui(ctx));
        let shapes = output.shapes.len();
        let primitives = context
            .tessellate(output.shapes, output.pixels_per_point)
            .len();
        Ok(HeadlessRenderSummary {
            shapes,
            primitives,
            displayed_panels: self.displayed_panels,
            displayed_samples: self.displayed_samples,
            displayed_columns: self.displayed_columns,
        })
    }
    /// Derive a reproducible seed for each requested job and preserve one-worker ownership.
    fn start(&mut self, kind: JobKind) -> Result<()> {
        self.registry.bind_domain(&mut self.session.domain)?;
        let child_seed = self
            .seed
            .wrapping_add(self.sequence.wrapping_mul(0x9e3779b97f4a7c15));
        self.worker
            .start(kind, &self.session.domain, &self.registry, child_seed)?;
        self.sequence = self.sequence.wrapping_add(1);
        self.last_error = None;
        self.status = format!("Running {kind:?}; declared inputs were copied");
        Ok(())
    }
    /// Store a recoverable failure without erasing retained numerical evidence.
    fn record_error(&mut self, error: XRayError) {
        self.status = "Calculation or file operation failed; retained evidence is unchanged".into();
        self.last_error = Some(error.to_string());
    }
    /// Record a failed UI operation, leaving successful operation-specific status messages intact.
    fn handle(&mut self, answer: Result<()>) {
        if let Err(error) = answer {
            self.record_error(error);
        }
    }
    /// Reset edit buffers from the installed configuration after accepted work or loading.
    fn sync_draft(&mut self) {
        self.draft = self.session.domain.config().clone();
        self.sampling_options =
            serde_json::to_string_pretty(&self.draft.projection_sampling.options)
                .unwrap_or_else(|_| "{}".into());
        self.qoi_limits = limit_fields(&self.draft);
    }
    /// Enumerate monitors only for an interactive native window, then request physical placement and maximization.
    /// Use primary-first desktop order. Enumeration failures remain visible and leave the window in its existing position.
    fn place_on_monitor(&mut self, ctx: &egui::Context) {
        let requested = self.session.domain.config().monitor;
        self.placed_monitor = Some(requested);
        let placement = (|| -> Result<MonitorPlacement> {
            let mut displays = display_info::DisplayInfo::all()
                .map_err(|e| XRayError::Worker(format!("monitor enumeration failed: {e}")))?;
            displays.sort_by_key(|d| (!d.is_primary, d.x, d.y, d.id));
            let geometry = displays
                .into_iter()
                .map(|d| MonitorGeometry {
                    name: d.friendly_name,
                    origin: [d.x as f32, d.y as f32],
                    size: [d.width as f32, d.height as f32],
                    is_primary: d.is_primary,
                })
                .collect::<Vec<_>>();
            plan_monitor_placement(&geometry, requested)
        })();
        match placement {
            Ok(placement) => {
                let scale = ctx.pixels_per_point();
                ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(false));
                ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(Pos2::new(
                    placement.physical_position[0] / scale,
                    placement.physical_position[1] / scale,
                )));
                ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
                self.monitor_status = Some(format!(
                    "Monitor request {} → native monitor {} ({})",
                    placement.requested_monitor, placement.selected_monitor, placement.monitor_name
                ));
            }
            Err(error) => {
                self.monitor_status = Some(format!(
                    "{error}; the window keeps its operating-system position"
                ))
            }
        }
    }
    /// Save current evidence to a newly created user-selected folder.
    fn save_bundle(&mut self) -> Result<()> {
        let files = self.session.export_bundle(&self.export_path)?;
        self.status = format!("Saved {} files to {}", files.len(), self.export_path);
        Ok(())
    }
    /// Load JSON evidence or workbook inputs using only an already compiled evaluator registry.
    fn open_input(&mut self) -> Result<()> {
        let path = PathBuf::from(&self.input_path);
        let config = self.session.domain.config();
        let mut session = if path
            .extension()
            .is_some_and(|x| x.eq_ignore_ascii_case("json"))
        {
            XRaySession::read_session(&path, &config.limits, &Default::default())?
        } else {
            let data = designopt_io::workbook::read_xlsx(&path, &Default::default())?;
            let evaluator_id = if crate::workbook::has_stored_samples(&data) {
                ""
            } else {
                config.evaluator_id.as_str()
            };
            let loaded = crate::workbook::read_xray_workbook(
                &path,
                evaluator_id,
                &config.evaluator_version,
                &config.limits,
                &Default::default(),
            )?;
            XRaySession::new(crate::XRayDomain::new(loaded)?)
        };
        self.registry.bind_domain(&mut session.domain)?;
        self.session = session;
        self.sync_draft();
        self.panel_page = 0;
        self.variable_page = 0;
        self.status = "Loaded native configuration; use Update to evaluate".into();
        Ok(())
    }
    /// Edit paginated solution bounds without model calls; accepted edits make previous evidence historical.
    fn box_controls(&mut self, ui: &mut egui::Ui) {
        let mut config = self.session.domain.config().clone();
        let pages = config.variables.len().div_ceil(6);
        self.variable_page = self.variable_page.min(pages.saturating_sub(1));
        ui.horizontal(|ui| {
            if ui.button("←").clicked() {
                self.variable_page = self.variable_page.saturating_sub(1);
            }
            ui.label(format!("Variables {}/{}", self.variable_page + 1, pages));
            if ui.button("→").clicked() && self.variable_page + 1 < pages {
                self.variable_page += 1;
            }
        });
        let mut changed = false;
        for (i, v) in config
            .variables
            .iter_mut()
            .enumerate()
            .skip(self.variable_page * 6)
            .take(6)
        {
            ui.push_id(i, |ui| {
                ui.label(v.label());
                changed |= ui
                    .add(
                        egui::Slider::new(&mut v.box_lower, v.lower..=v.box_upper)
                            .text("lower")
                            .max_decimals(8),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut v.box_upper, v.box_lower..=v.upper)
                            .text("upper")
                            .max_decimals(8),
                    )
                    .changed();
            });
        }
        if changed {
            let answer = self.session.domain.replace_config(config);
            match answer {
                Ok(()) => {
                    self.status =
                        "Solution bounds changed; use Update to replace historical samples".into();
                    self.sync_draft();
                }
                Err(error) => self.record_error(error),
            }
        }
    }
    /// Draw a bounded page of complete cached projections and apply deferred selection or face edits.
    fn projection_panels(&mut self, ui: &mut egui::Ui) {
        if self.render_limits.panels_per_page == 0 || self.render_limits.panels_per_page > 16 {
            ui.colored_label(Color32::LIGHT_RED, "Invalid GUI render limits");
            return;
        }
        let Some(result) = self.session.projection_result() else {
            ui.heading("Two-variable projection evidence");
            if self.session.domain.config().sample_data.is_some() {
                ui.label("Update Plot selects the stored rows and labels them. No model runs.");
            } else {
                ui.label("Update Plot evaluates the compiled Rust model on sampled full designs.");
            }
            ui.label("The displayed coordinates span the outer design space. Other coordinates stay within the selected box.");
            return;
        };
        let pages = result
            .projections
            .len()
            .div_ceil(self.render_limits.panels_per_page);
        self.panel_page = self.panel_page.min(pages.saturating_sub(1));
        ui.horizontal(|ui| {
            if ui.button("Previous panels").clicked() {
                self.panel_page = self.panel_page.saturating_sub(1);
            }
            ui.label(format!("Page {}/{}", self.panel_page + 1, pages));
            if ui.button("Next panels").clicked() && self.panel_page + 1 < pages {
                self.panel_page += 1;
            }
        });
        let mut selection = None;
        let mut edit = None;
        let current = self.session.projections_current();
        let busy = self.worker.is_busy();
        let stored = self.is_stored();
        let live = self.session.domain.config();
        let display = result.configuration.with_display_from(live);
        let panel_count = result
            .projections
            .len()
            .saturating_sub(self.panel_page * self.render_limits.panels_per_page)
            .min(self.render_limits.panels_per_page);
        let columns = projection_column_count(
            ui.available_width(),
            live.maximum_number_of_plots_per_row,
            panel_count,
        )
        .unwrap_or(1);
        self.displayed_columns = columns;
        let panel_width =
            ((ui.available_width() - 8.0 * (columns - 1) as f32) / columns as f32).max(280.0);
        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Grid::new("xray-projection-grid")
                .num_columns(columns)
                .spacing([8.0, 12.0])
                .show(ui, |ui| {
                    for (i, p) in result
                        .projections
                        .iter()
                        .enumerate()
                        .skip(self.panel_page * self.render_limits.panels_per_page)
                        .take(self.render_limits.panels_per_page)
                    {
                        self.displayed_panels += 1;
                        self.displayed_samples += p.samples.nrows();
                        let [a, b] = p.pair;
                        let producing = &result.configuration;
                        let (rect, response) = ui.allocate_exact_size(
                            Vec2::new(panel_width, 310.0),
                            Sense::click_and_drag(),
                        );
                        let plot = Rect::from_min_max(
                            rect.min + Vec2::new(65.0, 28.0),
                            rect.max - Vec2::new(22.0, 45.0),
                        );
                        let painter = ui.painter_at(rect);
                        painter.rect_filled(plot, 0.0, Color32::from_rgb(17, 24, 39));
                        let map = |coordinate: usize, value: f64, horizontal: bool| {
                            let v = &producing.variables[coordinate];
                            let fraction =
                                ((value - v.lower) / (v.upper - v.lower)).clamp(0.0, 1.0) as f32;
                            if horizontal {
                                plot.left() + fraction * plot.width()
                            } else {
                                plot.bottom() - fraction * plot.height()
                            }
                        };
                        for k in 0..=4 {
                            let f = k as f32 / 4.0;
                            let x = plot.left() + f * plot.width();
                            let y = plot.top() + f * plot.height();
                            painter.line_segment(
                                [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
                                Stroke::new(0.5_f32, Color32::DARK_GRAY),
                            );
                            painter.line_segment(
                                [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
                                Stroke::new(0.5_f32, Color32::DARK_GRAY),
                            );
                        }
                        let clipped = painter.with_clip_rect(plot);
                        // Independent layers, as in Python: a row can show several, and later layers draw on top.
                        for layer in SampleLayer::DRAWING_ORDER {
                            for r in 0..p.samples.nrows() {
                                let Some(color) = layer.color(p, r, &display) else {
                                    continue;
                                };
                                clipped.circle_filled(
                                    Pos2::new(
                                        map(a, p.samples[(r, a)], true),
                                        map(b, p.samples[(r, b)], false),
                                    ),
                                    2.1,
                                    Color32::from_rgb(color[0], color[1], color[2]),
                                );
                            }
                        }
                        let geometry_matches = live.variables.len() == producing.variables.len()
                            && live
                                .variables
                                .iter()
                                .zip(&producing.variables)
                                .all(|(current, prior)| current.name == prior.name);
                        let overlay = if geometry_matches {
                            &live.variables
                        } else {
                            &producing.variables
                        };
                        let box_rect = Rect::from_two_pos(
                            Pos2::new(
                                map(a, overlay[a].box_lower, true),
                                map(b, overlay[b].box_lower, false),
                            ),
                            Pos2::new(
                                map(a, overlay[a].box_upper, true),
                                map(b, overlay[b].box_upper, false),
                            ),
                        );
                        clipped.rect_stroke(
                            box_rect,
                            0.0,
                            Stroke::new(2.0_f32, Color32::LIGHT_BLUE),
                            egui::StrokeKind::Inside,
                        );
                        painter.text(
                            Pos2::new(plot.center().x, rect.top() + 8.0),
                            egui::Align2::CENTER_TOP,
                            format!(
                                "{} × {}{}{}",
                                display.variables[a].label(),
                                display.variables[b].label(),
                                if stored {
                                    point_count_text(p.samples.nrows())
                                } else {
                                    String::new()
                                },
                                if current {
                                    ""
                                } else {
                                    " · historical evidence"
                                }
                            ),
                            egui::FontId::proportional(14.0),
                            Color32::WHITE,
                        );
                        painter.text(
                            Pos2::new(plot.center().x, rect.bottom() - 3.0),
                            egui::Align2::CENTER_BOTTOM,
                            display.variables[a].label(),
                            egui::FontId::proportional(13.0),
                            Color32::LIGHT_GRAY,
                        );
                        painter.text(
                            Pos2::new(rect.left() + 3.0, plot.center().y),
                            egui::Align2::LEFT_CENTER,
                            &display.variables[b].name,
                            egui::FontId::proportional(12.0),
                            Color32::LIGHT_GRAY,
                        );
                        for (at, text) in [
                            (
                                plot.left_bottom(),
                                format!("{:.3}", producing.variables[a].lower),
                            ),
                            (
                                plot.right_bottom(),
                                format!("{:.3}", producing.variables[a].upper),
                            ),
                        ] {
                            painter.text(
                                at + Vec2::new(0.0, 4.0),
                                egui::Align2::CENTER_TOP,
                                text,
                                egui::FontId::monospace(11.0),
                                Color32::LIGHT_GRAY,
                            );
                        }
                        if !busy && geometry_matches {
                            if response.drag_started()
                                && let Some(pos) = response.interact_pointer_pos()
                            {
                                let candidates = [
                                    (a, false, (pos.x - box_rect.left()).abs()),
                                    (a, true, (pos.x - box_rect.right()).abs()),
                                    (b, false, (pos.y - box_rect.bottom()).abs()),
                                    (b, true, (pos.y - box_rect.top()).abs()),
                                ];
                                self.active_face = candidates
                                    .into_iter()
                                    .filter(|(_, _, distance)| *distance < 8.0)
                                    .min_by(|a, b| a.2.total_cmp(&b.2))
                                    .map(|(coordinate, upper, _)| DragFace {
                                        projection: i,
                                        coordinate,
                                        upper,
                                    });
                            }
                            if response.dragged()
                                && let Some(face) = self.active_face.filter(|f| f.projection == i)
                                && let Some(pos) = response.interact_pointer_pos()
                            {
                                let fraction = if face.coordinate == a {
                                    (pos.x - plot.left()) / plot.width()
                                } else {
                                    (plot.bottom() - pos.y) / plot.height()
                                };
                                let variable = &producing.variables[face.coordinate];
                                let value = variable.lower
                                    * (1.0 - fraction.clamp(0.0, 1.0) as f64)
                                    + variable.upper * fraction.clamp(0.0, 1.0) as f64;
                                edit = Some((face.coordinate, face.upper, value));
                            }
                            if response.drag_stopped() {
                                self.active_face = None;
                            }
                            if response.clicked()
                                && current
                                && let Some(pos) = response
                                    .interact_pointer_pos()
                                    .filter(|pos| plot.contains(*pos))
                            {
                                let fraction_x = ((pos.x - plot.left()) / plot.width()) as f64;
                                let fraction_y = ((plot.bottom() - pos.y) / plot.height()) as f64;
                                selection = Some((
                                    i,
                                    producing.variables[a].lower * (1.0 - fraction_x)
                                        + producing.variables[a].upper * fraction_x,
                                    producing.variables[b].lower * (1.0 - fraction_y)
                                        + producing.variables[b].upper * fraction_y,
                                ));
                            }
                        }
                        if self.displayed_panels.is_multiple_of(columns) {
                            ui.end_row();
                        }
                    }
                });
        });
        if let Some((i, x, y)) = selection {
            let answer = self.session.select_nearest(i, x, y).map(|_| ());
            self.handle(answer);
        }
        if let Some((coordinate, upper, value)) = edit {
            let mut config = self.session.domain.config().clone();
            let v = &mut config.variables[coordinate];
            if upper {
                v.box_upper = value.clamp(v.box_lower, v.upper);
            } else {
                v.box_lower = value.clamp(v.lower, v.box_upper);
            }
            let answer = self.session.domain.replace_config(config);
            self.handle(answer);
            self.sync_draft();
        }
    }
    /// Edit copied configuration records; validate every field before installing any change.
    /// A stored source has no model, sampler, or sample count, so the editor hides these controls.
    fn editor(&mut self, ctx: &egui::Context) {
        let mut open = self.show_editor;
        let mut apply = false;
        egui::Window::new("Configuration editor")
            .open(&mut open)
            .default_width(760.0)
            .show(ctx, |ui| {
                ui.add_enabled_ui(!self.worker.is_busy(), |ui| {
                    egui::ScrollArea::vertical()
                        .max_height(620.0)
                        .show(ui, |ui| apply = self.editor_contents(ui));
                });
            });
        self.show_editor = open;
        if apply {
            let answer = self.session.domain.stamp().and_then(|previous| {
                self.apply_editor()?;
                if previous != self.session.domain.stamp()?
                    || self.session.projection_result().is_none()
                {
                    self.refresh()
                } else {
                    self.status =
                        "Display updated; accepted numerical evidence was retained".into();
                    Ok(())
                }
            });
            self.handle(answer);
        }
    }
    /// Draw all editor fields for the draft configuration. Return true when the user pressed Apply.
    fn editor_contents(&mut self, ui: &mut egui::Ui) -> bool {
        let stored = self.is_stored();
        ui.label("Inputs stay unchanged until Apply. Invalid rows leave the complete live configuration unchanged.");
        if !stored {
            self.model_and_sampler_fields(ui);
        }
        ui.collapsing("Design intervals and exact solution bounds", |ui| {
            for (i, v) in self.draft.variables.iter_mut().enumerate() {
                ui.push_id(i, |ui| {
                    ui.label(v.label());
                    ui.horizontal_wrapped(|ui| {
                        let bounds = [
                            ("outer lower", &mut v.lower),
                            ("outer upper", &mut v.upper),
                            ("box lower", &mut v.box_lower),
                            ("box upper", &mut v.box_upper),
                        ];
                        for (label, value) in bounds {
                            ui.label(label);
                            ui.add(egui::DragValue::new(value).speed(0.01).max_decimals(17));
                        }
                    });
                });
            }
        });
        self.quantity_fields(ui);
        if !stored {
            ui.collapsing("Constant parameters", |ui| {
                for p in &mut self.draft.parameters {
                    ui.horizontal(|ui| {
                        ui.label(&p.name);
                        ui.add(
                            egui::DragValue::new(&mut p.value)
                                .speed(0.01)
                                .max_decimals(17),
                        );
                        ui.label(&p.unit);
                    });
                }
            });
        }
        self.pair_fields(ui);
        if !stored {
            self.optimization_fields(ui);
            ui.horizontal(|ui| {
                ui.label("Cooperative job deadline [s]");
                let seconds = &mut self.draft.limits.maximum_wall_time_seconds;
                ui.add(egui::DragValue::new(seconds).range(0.001..=86400.0));
            });
        }
        ui.button("Apply changes").clicked()
    }
    /// Draw the sample count, layout, sampler, and registered model fields of a model source.
    fn model_and_sampler_fields(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Samples per pair");
            let samples = &mut self.draft.samples_per_pair;
            ui.add(egui::DragValue::new(samples).range(1..=usize::MAX));
            ui.label("Batch size");
            let batch = &mut self.draft.batch_size;
            ui.add(egui::DragValue::new(batch).range(1..=1_000_000));
        });
        ui.horizontal(|ui| {
            ui.label("One-based monitor");
            ui.add(egui::DragValue::new(&mut self.draft.monitor).range(1..=128));
            ui.label("Maximum plot columns");
            let columns = &mut self.draft.maximum_number_of_plots_per_row;
            ui.add(egui::DragValue::new(columns).range(1..=16));
        });
        ui.horizontal(|ui| {
            ui.label("Projection sampling policy");
            egui::ComboBox::from_id_salt("projection-sampling")
                .selected_text(&self.draft.projection_sampling.id)
                .show_ui(ui, |ui| {
                    for (id, version) in self.registry.samplers.policies() {
                        let selected = self.draft.projection_sampling.id == id;
                        if ui
                            .selectable_label(selected, format!("{id} v{version}"))
                            .clicked()
                        {
                            self.draft.projection_sampling.id = id.into();
                            self.draft.projection_sampling.version = version.into();
                            self.sampling_options = "{}".into();
                        }
                    }
                });
        });
        ui.label("Sampler numerical options (JSON object)");
        ui.text_edit_multiline(&mut self.sampling_options);
        ui.horizontal(|ui| {
            ui.label("Registered Rust model");
            egui::ComboBox::from_id_salt("model")
                .selected_text(&self.draft.evaluator_id)
                .show_ui(ui, |ui| {
                    for (id, version) in self.registry.models() {
                        let selected = self.draft.evaluator_id == id;
                        if ui
                            .selectable_label(selected, format!("{id} v{version}"))
                            .clicked()
                        {
                            self.draft.evaluator_id = id.into();
                            self.draft.evaluator_version = version.into();
                        }
                    }
                });
        });
    }
    /// Draw the limit and color fields of the performance and physical feasibility quantities.
    fn quantity_fields(&mut self, ui: &mut egui::Ui) {
        let groups = [
            ("Performance", &mut self.draft.quantities),
            ("Physical feasibility", &mut self.draft.physical_quantities),
        ];
        for (group, quantities) in groups {
            ui.collapsing(format!("{group} quantities and inclusive limits"), |ui| {
                for (i, q) in quantities.iter_mut().enumerate() {
                    ui.push_id((group, i), |ui| {
                        ui.horizontal_wrapped(|ui| {
                            if group == "Performance" {
                                ui.checkbox(&mut q.active, &q.name);
                            } else {
                                ui.label(&q.name);
                            }
                            for side in ["lower", "upper"] {
                                ui.label(side);
                                let text = self
                                    .qoi_limits
                                    .entry(format!("{group}:{i}:{side}"))
                                    .or_default();
                                ui.add(egui::TextEdit::singleline(text).desired_width(110.0));
                            }
                            ui.color_edit_button_srgb(&mut q.violation_color);
                        });
                    });
                }
            });
        }
    }
    /// Draw the list of projection pairs with remove buttons and an add-pair control.
    fn pair_fields(&mut self, ui: &mut egui::Ui) {
        ui.collapsing("Projection pairs", |ui| {
            let mut remove = None;
            for (i, pair) in self.draft.desired_pairs.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(format!(
                        "{} × {}",
                        self.draft.variables[pair[0]].name, self.draft.variables[pair[1]].name
                    ));
                    if ui.small_button("Remove").clicked() {
                        remove = Some(i);
                    }
                });
            }
            if let Some(i) = remove {
                self.draft.desired_pairs.remove(i);
            }
            ui.horizontal(|ui| {
                for c in 0..2 {
                    let last = self.draft.variables.len() - 1;
                    let shown = &self.draft.variables[self.add_pair[c].min(last)].name;
                    egui::ComboBox::from_id_salt(("pair", c))
                        .selected_text(shown)
                        .show_ui(ui, |ui| {
                            for (i, v) in self.draft.variables.iter().enumerate() {
                                ui.selectable_value(&mut self.add_pair[c], i, &v.name);
                            }
                        });
                }
                if ui.button("Add pair").clicked() {
                    self.draft.desired_pairs.push(self.add_pair);
                }
            });
        });
    }
    /// Draw the optimization work and diagnostic fields. An edit stores explicit options in the draft.
    fn optimization_fields(&mut self, ui: &mut egui::Ui) {
        ui.collapsing("SSO work and diagnostics", |ui| {
            ui.label("Default full trimming examines more candidate boxes. Smaller limits can reduce solution quality.");
            let mut options = self.draft.effective_optimization_options();
            let mut changed = false;
            ui.horizontal(|ui| {
                ui.label("Samples per iteration");
                let samples = &mut options.number_samples;
                changed |= ui
                    .add(egui::DragValue::new(samples).range(1..=1_000_000))
                    .changed();
            });
            changed |= ui
                .checkbox(&mut options.retain_history, "Retain iteration diagnostics")
                .changed();
            changed |= ui
                .checkbox(
                    &mut options.save_evaluated_samples,
                    "Retain sampled designs in native diagnostics",
                )
                .changed();
            changed |= ui
                .checkbox(
                    &mut options.save_evaluation,
                    "Retain deficit matrices in native diagnostics",
                )
                .changed();
            if changed {
                self.draft.optimization_options = Some(options);
            }
        });
    }
    /// Parse all limit text and atomically install a complete validated edited configuration.
    fn apply_editor(&mut self) -> Result<()> {
        let mut config = self.draft.clone();
        config.projection_sampling.options = serde_json::from_str(&self.sampling_options)
            .map_err(|error| XRayError::InvalidInput(format!("invalid sampler JSON: {error}")))?;
        for (group, quantities) in [
            ("Performance", &mut config.quantities),
            ("Physical feasibility", &mut config.physical_quantities),
        ] {
            for (i, q) in quantities.iter_mut().enumerate() {
                for (side, value) in [("lower", &mut q.lower), ("upper", &mut q.upper)] {
                    let text = &self.qoi_limits[&format!("{group}:{i}:{side}")];
                    *value = designopt_io::csv::parse_optional_number(text)?.ok_or_else(|| {
                        XRayError::InvalidInput(
                            "quantity limits require a number or signed infinity".into(),
                        )
                    })?;
                }
            }
        }
        let mut domain = self.session.domain.clone();
        if config.evaluator_id != domain.config().evaluator_id
            || config.evaluator_version != domain.config().evaluator_version
        {
            domain.set_evaluator_input_provider(None)?;
        }
        if config.projection_sampling.id != domain.config().projection_sampling.id
            || config.projection_sampling.version != domain.config().projection_sampling.version
        {
            domain.set_sampler_input_provider(None)?;
        }
        domain.replace_config(config)?;
        self.registry.bind_domain(&mut domain)?;
        self.session.domain = domain;
        self.sync_draft();
        Ok(())
    }
}

impl eframe::App for XRayApp {
    /// Paint the native application and poll jobs once for this operating-system frame.
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.ui(ctx);
    }
}

/// Open the native desktop application and start initial projection work when no current evidence is present.
/// Call this only from an interactive main thread. Automated qualification uses `XRayApp::render_headless` instead.
pub fn run_native(session: XRaySession, registry: EvaluatorRegistry, seed: u64) -> Result<()> {
    let mut app = XRayApp::new(session, registry, seed);
    app.native_window = true;
    let suffix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |x| x.as_secs());
    app.export_path = format!("xray-export-{suffix}");
    if !app.session.projections_current() {
        app.refresh()?;
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 900.0]),
        ..Default::default()
    };
    eframe::run_native(
        "DesignOpt Box X-Ray",
        options,
        Box::new(move |_cc| Ok(Box::new(app))),
    )
    .map_err(|e| XRayError::Worker(format!("native window failed: {e}")))
}

/// Build persistent exact-text fields for finite and infinite quantity limits.
fn limit_fields(config: &XRayConfig) -> BTreeMap<String, String> {
    let mut fields = BTreeMap::new();
    for (group, quantities) in [
        ("Performance", &config.quantities),
        ("Physical feasibility", &config.physical_quantities),
    ] {
        for (i, q) in quantities.iter().enumerate() {
            fields.insert(format!("{group}:{i}:lower"), q.lower.to_string());
            fields.insert(format!("{group}:{i}:upper"), q.upper.to_string());
        }
    }
    fields
}
/// Return the text that counts the points of one stored plot, with a singular form for one point.
fn point_count_text(count: usize) -> String {
    format!(" · {count} {}", if count == 1 { "point" } else { "points" })
}

/// Draw one category's exact color and explanatory label in the native legend.
fn legend(ui: &mut egui::Ui, color: [u8; 3], text: &str) {
    ui.horizontal_wrapped(|ui| {
        ui.colored_label(Color32::from_rgb(color[0], color[1], color[2]), "●");
        ui.label(text);
    });
}
