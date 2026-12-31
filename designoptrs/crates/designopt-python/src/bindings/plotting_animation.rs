//! Animation writers: numbered SVG frame sequences with a manifest, and GIF files.

use super::native_error;
use super::plotting::PySvgPlot;
use super::scalars::checked_extract;
use designopt_plotting::SvgPlot;
use designopt_plotting::animation::{
    AnimationOptions, FRAME_MANIFEST_FILE, FRAME_SEQUENCE_SCHEMA, GifOptions, GifSummary,
    write_frame_sequence, write_gif,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// Write a list of SVG frames as a numbered frame sequence with a manifest, as one set.
///
/// The files are `parent/name/frame_0000.svg`, ... and the manifest `frames.json`. Build the frames in
/// Python, for example one `objective_progress_svg(..., frame=k)` per frame `k`. Every frame must have the
/// size of the first frame. The function writes the whole set or nothing.
///
/// Inputs: an existing folder `parent`, one portable folder `name`, at least one frame, and the
/// playback options: `frames_per_second` (finite, positive), `initial_frame` (a written frame;
/// None shows the first one), `selected_frames` (nonempty, without repeats; None writes every
/// frame), `slider_label`, and `title`. An existing `parent/name` is replaced only after every
/// frame is written. Output: `{"folder", "frames", "files", "initial_position", "plotted",
/// "skipped"}`; the counts sum the counts of the written frames. Errors: `ValueError` for invalid
/// options, names, or frame sizes, and `OSError` when staging or publication fails.
#[pyfunction(name = "write_frame_sequence", signature = (parent, name, plots, *, frames_per_second=5.0, initial_frame=None, selected_frames=None, slider_label="frame".to_string(), title=String::new()), text_signature = "(parent, name, plots, *, frames_per_second=5.0, initial_frame=None, selected_frames=None, slider_label='frame', title='')")]
#[allow(
    clippy::too_many_arguments,
    reason = "The folder, the frames, and each playback option are distinct public keywords."
)]
fn py_write_frame_sequence<'py>(
    py: Python<'py>,
    parent: PathBuf,
    name: &str,
    plots: Vec<PyRef<'py, PySvgPlot>>,
    #[pyo3(from_py_with = checked_extract)] frames_per_second: f64,
    #[pyo3(from_py_with = checked_extract)] initial_frame: Option<usize>,
    #[pyo3(from_py_with = checked_extract)] selected_frames: Option<Vec<usize>>,
    slider_label: String,
    title: String,
) -> PyResult<Bound<'py, PyDict>> {
    let options = AnimationOptions {
        frames_per_second,
        initial_frame,
        selected_frames,
        slider_label,
        title,
    };
    let sequence = write_frame_sequence(&parent, name, plots.len(), &options, |index| {
        Ok(plots[index].inner.clone())
    })
    .map_err(native_error)?;
    let output = PyDict::new(py);
    output.set_item("folder", sequence.folder.to_string_lossy().into_owned())?;
    output.set_item("frames", sequence.frames)?;
    output.set_item(
        "files",
        sequence
            .files
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect::<Vec<_>>(),
    )?;
    output.set_item("initial_position", sequence.initial_position)?;
    output.set_item("plotted", sequence.plotted)?;
    output.set_item("skipped", sequence.skipped)?;
    Ok(output)
}

/// Write a list of SVG frames as one GIF file.
///
/// Every frame must have the size of the first frame. `workers` threads render and quantize the frames, and
/// the frames are written in list order, so the file does not depend on the thread count.
///
/// Inputs: the target `path` (its folder must exist), at least one frame, and the GIF options:
/// `frames_per_second` (rate of the default delay), `frame_delay_milliseconds` (finite, positive,
/// at most 655350; None is `round(1000 / frames_per_second)`), `loop_count` (repeats after the
/// first play; 0 repeats forever), `comment`, `scale` (raster pixels per SVG pixel, finite and positive;
/// None, the default, takes 1 when the shorter side of the first frame is then 600 to 1000 pixels and
/// otherwise the scale that puts that side at the nearer bound),
/// `quantization_speed` (1 to 30; 1 gives the best colors and is the slowest), and `workers` (the
/// thread count, at least one; None, the default, uses every available thread; 1 renders one frame
/// after the other). Output: `{"path", "frame_count", "width", "height", "delay_centiseconds",
/// "font_faces", "plotted", "skipped"}`; `font_faces=0` means that no text was rendered. Errors:
/// `ValueError("workers must be at least one")` for `workers=0`, before any file work. A failed
/// export keeps an existing file at `path`.
#[pyfunction(name = "write_gif", signature = (path, plots, *, frames_per_second=5.0, frame_delay_milliseconds=None, loop_count=0, comment=None, scale=None, quantization_speed=10, workers=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "The path, the frames, and each GIF option are distinct public keywords."
)]
fn py_write_gif<'py>(
    py: Python<'py>,
    path: PathBuf,
    plots: Vec<PyRef<'py, PySvgPlot>>,
    #[pyo3(from_py_with = checked_extract)] frames_per_second: f64,
    #[pyo3(from_py_with = checked_extract)] frame_delay_milliseconds: Option<f64>,
    #[pyo3(from_py_with = checked_extract)] loop_count: u16,
    comment: Option<String>,
    #[pyo3(from_py_with = checked_extract)] scale: Option<f64>,
    #[pyo3(from_py_with = checked_extract)] quantization_speed: i32,
    #[pyo3(from_py_with = checked_extract)] workers: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut options = GifOptions {
        frame_delay_milliseconds,
        loop_count,
        comment,
        scale,
        quantization_speed,
        ..GifOptions::default()
    };
    if let Some(workers) = workers {
        options.workers = super::distance::worker_count(workers)?;
    }
    // The worker threads of the writer cannot touch Python objects, so they read native copies.
    let plots: Vec<SvgPlot> = plots.iter().map(|plot| plot.inner.clone()).collect();
    let summary = write_gif(&path, plots.len(), frames_per_second, &options, |index| {
        Ok(plots[index].clone())
    })
    .map_err(native_error)?;
    gif_summary(py, &summary)
}

/// Copy a native `GifSummary` into the `GifSummary` dictionary: `path`, `frame_count`, `width`,
/// `height`, `delay_centiseconds`, `font_faces` (0 when no text was rendered), `plotted`, and
/// `skipped` (the sums of the frame counts).
pub(super) fn gif_summary<'py>(
    py: Python<'py>,
    summary: &GifSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("path", summary.path.to_string_lossy().into_owned())?;
    output.set_item("frame_count", summary.frame_count)?;
    output.set_item("width", summary.width)?;
    output.set_item("height", summary.height)?;
    output.set_item("delay_centiseconds", summary.delay_centiseconds)?;
    output.set_item("font_faces", summary.font_faces)?;
    output.set_item("plotted", summary.plotted)?;
    output.set_item("skipped", summary.skipped)?;
    Ok(output)
}

/// Register the frame-sequence and GIF writers and the manifest names.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("FRAME_MANIFEST_FILE", FRAME_MANIFEST_FILE)?;
    module.add("FRAME_SEQUENCE_SCHEMA", FRAME_SEQUENCE_SCHEMA)?;
    module.add_function(wrap_pyfunction!(py_write_frame_sequence, module)?)?;
    module.add_function(wrap_pyfunction!(py_write_gif, module)?)?;
    Ok(())
}
