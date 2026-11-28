//! Animation of SVG views: numbered frame sequences with a manifest, and optional GIF export.
//!
//! Behavior: [`write_frame_sequence`] calls a render closure once per written frame, in ascending
//! frame order, and writes each SVG frame before the next call. It writes the frames as
//! `NAME/frame_0000.svg`, `NAME/frame_0001.svg`, ... (zero-based, at least four digits) and a
//! manifest [`FRAME_MANIFEST_FILE`] into a staging folder, and then replaces an earlier `NAME`
//! folder as one set. [`crate::output::write_gallery_index`] shows such a folder as one figure with
//! a slider and a play button. With the Cargo feature `gif-export`, `GifWriter` and `write_gif`
//! render the same frames to pixels and write one animated GIF file. `write_gif` builds and
//! rasterizes its frames on several threads (`GifOptions::workers`) and writes them in frame
//! order, so the file does not depend on the thread count. No video is written.
//!
//! Theory: a view computes its layout from the whole data record, not from the shown frame, so
//! every frame has one width and height; the writers reject a sequence whose frames differ in size,
//! because a slider or a GIF cannot show them at one scale. Streaming keeps at most one frame in
//! memory (one small batch of frames per call when a GIF uses several threads), so long runs do
//! not need memory in proportion to the frame count. The staged publication
//! keeps an earlier result whole when a render, a write, or a validation fails; it does not provide
//! crash durability, as `SvgPlot::write` does not. GIF frames hold at most 256 colors: the encoder
//! quantizes each rendered frame with the NeuQuant method (a self-organizing color map), so smooth
//! color ramps can show bands.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{DesignOptError, Result, SvgPlot, invalid, invalid_xml_character};
use designopt_core::rename_staged;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Name of the manifest of a frame-sequence folder.
pub const FRAME_MANIFEST_FILE: &str = "frames.json";

/// Schema identifier written into every manifest.
pub const FRAME_SEQUENCE_SCHEMA: &str = "designopt.frame-sequence/1";

/// Playback and selection options of a frame sequence.
#[derive(Clone, Debug)]
pub struct AnimationOptions {
    /// Playback rate of the index slider in frames per second, finite and positive. Default 5.0,
    /// as DesignOptPy `AnimationOptions.frames_per_second`.
    pub frames_per_second: f64,
    /// Zero-based frame shown first; `None` shows the last written frame (DesignOptPy
    /// `initial_frame=-1`). It must be one of the written frames.
    pub initial_frame: Option<usize>,
    /// Zero-based frames to write, nonempty and without duplicates; `None` writes every frame. The
    /// writer renders and lists them in ascending frame order, so the slider always moves forward
    /// in time. DesignOptPy's slider covers every frame and `selected_frames` picks only exported
    /// images; here the written frames are the frames of the slider.
    pub selected_frames: Option<Vec<usize>>,
    /// Text beside the slider. Default "frame" (the line-search view uses "trial").
    pub slider_label: String,
    /// Heading of the sequence in `index.html`; empty uses the relative folder path.
    pub title: String,
}

impl Default for AnimationOptions {
    /// Return 5 frames per second, the last frame first, every frame, the slider label "frame",
    /// and no title.
    fn default() -> Self {
        Self {
            frames_per_second: 5.0,
            initial_frame: None,
            selected_frames: None,
            slider_label: "frame".into(),
            title: String::new(),
        }
    }
}

impl AnimationOptions {
    /// Validate the frame rate (finite, positive), the selection (nonempty, no duplicates), and
    /// the two texts (at most 4096 bytes, no characters that XML forbids).
    ///
    /// The frame range checks need the frame count; [`write_frame_sequence`] makes them.
    pub fn validate(&self) -> Result<()> {
        if !self.frames_per_second.is_finite() || self.frames_per_second <= 0.0 {
            return Err(invalid("frames_per_second must be finite and positive"));
        }
        if let Some(selected) = &self.selected_frames {
            if selected.is_empty() {
                return Err(invalid("selected_frames must not be empty"));
            }
            let mut sorted = selected.clone();
            sorted.sort_unstable();
            if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(invalid("selected_frames must not repeat a frame"));
            }
        }
        for text in [&self.slider_label, &self.title] {
            if text.len() > 4096 || text.chars().any(invalid_xml_character) {
                return Err(invalid(
                    "slider_label and title must be at most 4096 bytes of valid XML text",
                ));
            }
        }
        Ok(())
    }

    /// Return the written frames in ascending order and the position of the initial frame among
    /// them, for `frame_count` frames.
    fn written_frames(&self, frame_count: usize) -> Result<(Vec<usize>, usize)> {
        self.validate()?;
        let mut frames = match &self.selected_frames {
            Some(selected) => {
                if let Some(&k) = selected.iter().find(|&&k| k >= frame_count) {
                    return Err(invalid(&format!(
                        "selected frame {k} is outside the {frame_count} frames"
                    )));
                }
                selected.clone()
            }
            None => (0..frame_count).collect(),
        };
        frames.sort_unstable();
        let position = match self.initial_frame {
            None => frames.len() - 1,
            Some(k) if k >= frame_count => {
                return Err(invalid(&format!(
                    "initial_frame {k} is outside the {frame_count} frames"
                )));
            }
            Some(k) => frames.iter().position(|&f| f == k).ok_or_else(|| {
                invalid(&format!(
                    "initial_frame {k} is not one of the written frames"
                ))
            })?,
        };
        Ok((frames, position))
    }
}

/// A written frame sequence.
#[derive(Clone, Debug)]
pub struct FrameSequence {
    /// Absolute path of the sequence folder.
    pub folder: PathBuf,
    /// Written zero-based frame indices, ascending (the manifest order).
    pub frames: Vec<usize>,
    /// Written SVG files, in the order of `frames`.
    pub files: Vec<PathBuf>,
    /// Position in `frames` of the frame shown first.
    pub initial_position: usize,
    /// Sum of the `SvgPlot::plotted` counts of the written frames.
    pub plotted: usize,
    /// Sum of the `SvgPlot::skipped` counts of the written frames.
    pub skipped: usize,
}

/// Manifest of a frame-sequence folder, as written into [`FRAME_MANIFEST_FILE`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FrameManifest {
    /// Always [`FRAME_SEQUENCE_SCHEMA`].
    pub(crate) schema: String,
    /// Heading of the sequence; empty uses the folder path.
    pub(crate) title: String,
    /// Number of frames of the view, written or not.
    pub(crate) frame_count: usize,
    /// Playback rate of the slider, finite and positive.
    pub(crate) frames_per_second: f64,
    /// Text beside the slider.
    pub(crate) slider_label: String,
    /// Position in `frames` of the frame shown first.
    pub(crate) initial_position: usize,
    /// Written frames in ascending order.
    pub(crate) frames: Vec<ManifestFrame>,
}

/// One written frame of a manifest.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ManifestFrame {
    /// Zero-based frame index.
    pub(crate) frame: usize,
    /// File name of the frame inside the sequence folder.
    pub(crate) file: String,
}

/// Read and check the manifest at `path`: strict JSON with the schema [`FRAME_SEQUENCE_SCHEMA`],
/// at least one frame in strictly ascending order below `frame_count`, a valid initial position, a
/// finite positive frame rate, and plain file names that exist in the folder of the manifest.
///
/// Errors: an input error that names the manifest path when the file cannot be read or breaks a
/// rule.
pub(crate) fn read_manifest(path: &Path) -> Result<FrameManifest> {
    let fail = |reason: String| {
        DesignOptError::InvalidInput(format!(
            "frame-sequence manifest {} is invalid: {reason}",
            path.display()
        ))
    };
    let text = fs::read_to_string(path).map_err(|error| fail(error.to_string()))?;
    let manifest: FrameManifest =
        serde_json::from_str(&text).map_err(|error| fail(error.to_string()))?;
    if manifest.schema != FRAME_SEQUENCE_SCHEMA {
        return Err(fail(format!("schema is not {FRAME_SEQUENCE_SCHEMA}")));
    }
    if manifest.frames.is_empty()
        || manifest.initial_position >= manifest.frames.len()
        || !manifest.frames_per_second.is_finite()
        || manifest.frames_per_second <= 0.0
        || manifest
            .frames
            .windows(2)
            .any(|pair| pair[0].frame >= pair[1].frame)
        || manifest
            .frames
            .last()
            .is_some_and(|last| last.frame >= manifest.frame_count)
    {
        return Err(fail(
            "frames, initial position, or frame rate are out of range".into(),
        ));
    }
    let folder = path.parent().unwrap_or_else(|| Path::new("."));
    for frame in &manifest.frames {
        let plain = !frame.file.is_empty()
            && !frame.file.contains(['/', '\\', ':'])
            && frame.file != "."
            && frame.file != "..";
        if !plain || !folder.join(&frame.file).is_file() {
            return Err(fail(format!("frame file {:?} is missing", frame.file)));
        }
    }
    Ok(manifest)
}

/// Check one portable folder name: not empty, `.`, or `..`, and none of `< > : " | ? * / \`, the
/// rule of `output::create_run_folder_at`.
fn check_folder_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains(['<', '>', ':', '"', '|', '?', '*', '/', '\\'])
    {
        return Err(DesignOptError::InvalidInput(format!(
            "sequence folder name {name:?} must be one portable folder name without path traversal"
        )));
    }
    Ok(())
}

/// Return the root width and height of a generated SVG document in pixels.
fn svg_size(plot: &SvgPlot) -> Result<(u32, u32)> {
    let end = plot
        .svg
        .find('>')
        .filter(|_| plot.svg.starts_with("<svg "))
        .ok_or_else(|| invalid("frame must be a generated SVG document"))?;
    let root = &plot.svg[..end];
    Ok((
        crate::panels::dimension(root, "width")?,
        crate::panels::dimension(root, "height")?,
    ))
}

/// Return a typed I/O error that names the action and the path.
fn io_error(action: &str, path: &Path, error: impl std::fmt::Display) -> DesignOptError {
    DesignOptError::Io(format!("{action} {}: {error}", path.display()))
}

/// Write the frames of one view as a numbered SVG sequence with a manifest, as one set.
///
/// Inputs: `parent` is an existing folder, for example a run folder. `name` is one portable folder
/// name, such as `"gradient_progress"`. `frame_count` is the number of frames of the view (at least
/// one), usually `data.frame_count()` of a progress view. `options` sets the rate, the first frame,
/// the selection, and the texts. `render(k)` returns the SVG of zero-based frame `k`; it is called
/// once per written frame, in ascending frame order, only after every check below has passed.
///
/// Output: the written [`FrameSequence`]. The folder `parent/name` then holds
/// `frame_{k:0w$}.svg` for each written frame `k`, with `w = max(4, digits(frame_count - 1))`, and
/// [`FRAME_MANIFEST_FILE`] with the schema [`FRAME_SEQUENCE_SCHEMA`], the title, the frame count, the
/// frame rate, the slider label, the initial position, and the list of frames and files.
///
/// Every frame and the manifest are written into a temporary sibling folder first; each frame is
/// written before the next `render` call, so memory does not grow with the frame count. After
/// success, an existing `parent/name` moves to a temporary backup, the new folder takes its name,
/// and the backup is removed; a failed rename restores the backup. A `render` error, a write error,
/// or a size error leaves an existing `parent/name` unchanged and removes the temporary folder.
/// Crash durability is not provided.
///
/// Errors: an input error before any `render` call when `frame_count` is zero, `options` are invalid
/// or out of range, `name` is not portable, or `parent` is not an existing folder; an input error
/// when a frame is not a generated SVG document or has another root size than the first frame
/// ("frame {k} is {w}x{h} pixels; frame sequences need one size"); the error of `render`; an I/O
/// error when staging, writing, or publication fails.
pub fn write_frame_sequence<F>(
    parent: impl AsRef<Path>,
    name: &str,
    frame_count: usize,
    options: &AnimationOptions,
    mut render: F,
) -> Result<FrameSequence>
where
    F: FnMut(usize) -> Result<SvgPlot>,
{
    let parent = parent.as_ref();
    if frame_count == 0 {
        return Err(invalid("frame sequences need at least one frame"));
    }
    let (frames, initial_position) = options.written_frames(frame_count)?;
    check_folder_name(name)?;
    if !parent.is_dir() {
        return Err(DesignOptError::InvalidInput(format!(
            "parent folder {} of a frame sequence does not exist",
            parent.display()
        )));
    }
    let digits = (frame_count - 1).max(1).ilog10() as usize + 1;
    let width = digits.max(4);
    let file_name = |frame: usize| format!("frame_{frame:0width$}.svg");
    let staging = tempfile::Builder::new()
        .prefix(".designopt-frames-")
        .tempdir_in(parent)
        .map_err(|error| io_error("stage frame sequence in", parent, error))?;
    let mut size = None;
    let (mut plotted, mut skipped) = (0usize, 0usize);
    let mut entries = Vec::with_capacity(frames.len());
    for &frame in &frames {
        let plot = render(frame)?;
        let shape = svg_size(&plot)?;
        if size.is_some_and(|first| first != shape) {
            return Err(invalid(&format!(
                "frame {frame} is {}x{} pixels; frame sequences need one size",
                shape.0, shape.1
            )));
        }
        size = Some(shape);
        let path = staging.path().join(file_name(frame));
        fs::write(&path, plot.svg.as_bytes()).map_err(|error| io_error("write", &path, error))?;
        plotted = plotted.saturating_add(plot.plotted);
        skipped = skipped.saturating_add(plot.skipped);
        entries.push(ManifestFrame {
            frame,
            file: file_name(frame),
        });
    }
    let manifest = FrameManifest {
        schema: FRAME_SEQUENCE_SCHEMA.into(),
        title: options.title.clone(),
        frame_count,
        frames_per_second: options.frames_per_second,
        slider_label: options.slider_label.clone(),
        initial_position,
        frames: entries,
    };
    let manifest_path = staging.path().join(FRAME_MANIFEST_FILE);
    let text = serde_json::to_string_pretty(&manifest)
        .map_err(|error| io_error("encode", &manifest_path, error))?;
    fs::write(&manifest_path, text).map_err(|error| io_error("write", &manifest_path, error))?;
    let target = parent.join(name);
    publish_folder(staging, &target, parent)?;
    let folder =
        std::path::absolute(&target).map_err(|error| io_error("locate", &target, error))?;
    Ok(FrameSequence {
        files: frames.iter().map(|&f| folder.join(file_name(f))).collect(),
        folder,
        frames,
        initial_position,
        plotted,
        skipped,
    })
}

/// Replace `target` with the staged folder. An existing `target` moves into a temporary backup
/// folder first and is removed after success, or moved back when the rename of the staged folder
/// fails. When that restore also fails, the backup folder stays on disk and the error names it, so
/// the earlier set is never deleted by a failed export. Each of the three renames goes through
/// [`designopt_core::rename_staged`], which retries a rename that Windows refuses for up to 1.91 s,
/// for example while a virus scanner or the search indexer holds a new frame file open.
fn publish_folder(staging: tempfile::TempDir, target: &Path, parent: &Path) -> Result<()> {
    let backup = if fs::symlink_metadata(target).is_ok() {
        let holder = tempfile::Builder::new()
            .prefix(".designopt-frames-old-")
            .tempdir_in(parent)
            .map_err(|error| io_error("prepare the backup of", target, error))?;
        let moved = holder.path().join("previous");
        rename_staged(target, &moved).map_err(|error| io_error("move aside", target, error))?;
        Some((holder, moved))
    } else {
        None
    };
    if let Err(error) = rename_staged(staging.path(), target) {
        // Restore the earlier set; the staged folder is removed when `staging` drops.
        if let Some((holder, moved)) = backup
            && rename_staged(&moved, target).is_err()
        {
            let kept = holder.keep().join("previous");
            return Err(DesignOptError::Io(format!(
                "publish {}: {error}; the earlier frames stay in {}",
                target.display(),
                kept.display()
            )));
        }
        return Err(io_error("publish", target, error));
    }
    // The staged path no longer exists; keep `staging` from trying to remove it.
    let _ = staging.keep();
    // Dropping the backup holder removes the earlier set.
    drop(backup);
    Ok(())
}

#[cfg(feature = "gif-export")]
pub use gif_export::{GifOptions, GifSummary, GifWriter, write_gif};

/// GIF export of SVG frames: `resvg` renders each frame, the `gif` crate encodes it.
#[cfg(feature = "gif-export")]
mod gif_export {
    use super::{io_error, svg_size};
    use crate::{DesignOptError, Result, SvgPlot, invalid};
    use designopt_core::parallel::{WorkerCount, map_ordered};
    use resvg::{tiny_skia, usvg};
    use std::io::{BufWriter, Write};
    use std::path::{Path, PathBuf};

    /// Largest raster side of a GIF frame, in pixels.
    const MAX_SIDE: u32 = 16384;
    /// Largest raster area of a GIF frame, in pixels (64 MiB of RGBA).
    const MAX_PIXELS: u64 = 16_777_216;
    /// Largest frame delay in milliseconds: 65535 hundredths of a second, the 16-bit GIF field.
    const MAX_DELAY_MILLISECONDS: f64 = 655_350.0;
    /// Frames per thread in one batch of [`GifWriter::write_frames`]. Several frames per thread
    /// even out small differences in frame time; a fixed number keeps the memory of a batch
    /// independent of the frame count.
    const FRAMES_PER_THREAD: usize = 4;

    /// Timing, loop, comment, scale, color quantization, and thread count of a GIF export.
    #[derive(Clone, Debug)]
    pub struct GifOptions {
        /// Delay of every frame in milliseconds: finite, positive, at most 655350 (65535
        /// hundredths). `None` (default): `round_ties_even(1000 / frames_per_second)`.
        /// DesignOptPy `gif_options["duration"]`.
        pub frame_delay_milliseconds: Option<f64>,
        /// Repeats after the first play; 0 (default) repeats forever. DesignOptPy and Pillow
        /// `loop`.
        pub loop_count: u16,
        /// Text of one comment extension, written as UTF-8 bytes, or `None` (default).
        /// DesignOptPy `gif_options["comment"]`.
        pub comment: Option<String>,
        /// Raster pixels per SVG pixel, finite in `(0, 8]`. Default 1.0 (one GIF pixel per SVG
        /// pixel).
        pub scale: f64,
        /// NeuQuant sampling speed, `1..=30`. Default 10; 1 gives the best colors and is the
        /// slowest. A faster speed samples fewer pixels and can choose worse colors.
        pub quantization_speed: i32,
        /// Threads that build, rasterize, and quantize the frames of
        /// [`GifWriter::write_frames`], which [`write_gif`] and `azimuth_rotation_gif` use.
        /// Default: [`WorkerCount::available`], every thread that the system reports.
        /// [`WorkerCount::ONE`] builds and writes each frame on the calling thread before the
        /// next one. The written file is byte-identical for every count; only the run time and the
        /// memory change (see [`GifWriter::write_frames`]).
        pub workers: WorkerCount,
    }

    impl Default for GifOptions {
        /// Return the rate-based delay, an infinite loop, no comment, scale 1, speed 10, and
        /// every available thread.
        fn default() -> Self {
            Self {
                frame_delay_milliseconds: None,
                loop_count: 0,
                comment: None,
                scale: 1.0,
                quantization_speed: 10,
                workers: WorkerCount::available(),
            }
        }
    }

    impl GifOptions {
        /// Validate an explicit delay (finite, positive, at most 655350 ms), the scale (finite in
        /// `(0, 8]`), the quantization speed (`1..=30`), and the comment (at most 65535 bytes).
        pub fn validate(&self) -> Result<()> {
            if let Some(delay) = self.frame_delay_milliseconds
                && !(delay.is_finite() && delay > 0.0 && delay <= MAX_DELAY_MILLISECONDS)
            {
                return Err(invalid(
                    "GIF delay must be positive, finite, and at most 655350 milliseconds",
                ));
            }
            if !(self.scale.is_finite() && self.scale > 0.0 && self.scale <= 8.0) {
                return Err(invalid("GIF scale must be finite and within (0, 8]"));
            }
            if !(1..=30).contains(&self.quantization_speed) {
                return Err(invalid("GIF quantization_speed must be within 1..=30"));
            }
            if self.comment.as_ref().is_some_and(|c| c.len() > 65_535) {
                return Err(invalid("GIF comment must be at most 65535 bytes"));
            }
            Ok(())
        }
    }

    /// Summary of a written GIF file.
    #[derive(Clone, Debug)]
    pub struct GifSummary {
        /// Path of the published file.
        pub path: PathBuf,
        /// Number of written frames.
        pub frame_count: usize,
        /// Raster width in pixels.
        pub width: u16,
        /// Raster height in pixels.
        pub height: u16,
        /// Stored delay of every frame, `floor(delay_milliseconds / 10)` hundredths of a second
        /// (the Pillow rule). A delay under 10 ms is stored as 0, which viewers replace with their
        /// own default.
        pub delay_centiseconds: u16,
        /// Font faces available to the renderer; zero means that text was not rendered.
        pub font_faces: usize,
        /// Sum of the `SvgPlot::plotted` counts of the frames.
        pub plotted: usize,
        /// Sum of the `SvgPlot::skipped` counts of the frames.
        pub skipped: usize,
    }

    /// Output of the encoder: a buffered temporary sibling of the target file.
    type Sink = BufWriter<tempfile::NamedTempFile>;

    /// One frame that a worker thread built, rasterized, and quantized for
    /// [`GifWriter::write_frames`].
    struct BuiltFrame {
        /// Root width and height of the SVG frame, in pixels.
        shape: (u32, u32),
        /// Raster width and height, in pixels.
        raster: (u16, u16),
        /// The `SvgPlot::plotted` and `SvgPlot::skipped` counts of the frame.
        counts: (usize, usize),
        /// The quantized frame, or its parse or allocation error. The writer reports this error
        /// only after its size check, the order of [`GifWriter::write_frame`].
        pixels: Result<gif::Frame<'static>>,
    }

    /// Return the root size of frame `index` and its raster size, `ceil(side * scale)` pixels.
    ///
    /// Errors: an input error when the frame is not a generated SVG document, or when the raster
    /// has a zero side, a side above 16384 pixels, or more than 16,777,216 pixels.
    fn frame_size(plot: &SvgPlot, index: usize, scale: f64) -> Result<((u32, u32), (u16, u16))> {
        let shape = svg_size(plot)?;
        let raster = (
            (shape.0 as f64 * scale).ceil() as u64,
            (shape.1 as f64 * scale).ceil() as u64,
        );
        if raster.0 > MAX_SIDE as u64
            || raster.1 > MAX_SIDE as u64
            || raster.0 * raster.1 > MAX_PIXELS
            || raster.0 == 0
            || raster.1 == 0
        {
            return Err(invalid(&format!(
                "GIF frame {index} needs {}x{} pixels; each side must be at most 16384 and the area at most 16777216 pixels",
                raster.0, raster.1
            )));
        }
        Ok((shape, (raster.0 as u16, raster.1 as u16)))
    }

    /// Parse frame `index`, render it on white at `raster` pixels and `scale` raster pixels per
    /// SVG pixel, and quantize it to at most 256 colors with the NeuQuant sampling `speed`.
    ///
    /// Input: the raster size from [`frame_size`]. Output: the indexed GIF frame with its own
    /// palette and a zero delay. The result depends only on the inputs, so every thread gives the
    /// same frame. Errors: an I/O error that names the frame when parsing or allocation fails.
    fn rasterize(
        plot: &SvgPlot,
        index: usize,
        raster: (u16, u16),
        scale: f64,
        speed: i32,
        parser: &usvg::Options<'_>,
    ) -> Result<gif::Frame<'static>> {
        let tree = usvg::Tree::from_str(&plot.svg, parser)
            .map_err(|error| DesignOptError::Io(format!("parse GIF frame {index}: {error}")))?;
        let mut pixmap = tiny_skia::Pixmap::new(raster.0.into(), raster.1.into())
            .ok_or_else(|| DesignOptError::Io(format!("allocate GIF frame {index}")))?;
        // An opaque white background makes the premultiplied pixels equal straight RGBA.
        pixmap.fill(tiny_skia::Color::WHITE);
        resvg::render(
            &tree,
            tiny_skia::Transform::from_scale(scale as f32, scale as f32),
            &mut pixmap.as_mut(),
        );
        let mut rgba = pixmap.take();
        Ok(gif::Frame::from_rgba_speed(
            raster.0, raster.1, &mut rgba, speed,
        ))
    }

    /// Streaming GIF file: frames go in one at a time or in batches and are written in order.
    ///
    /// The writer holds the encoder on a temporary sibling file, the canvas size of the first
    /// frame, the delay, the counts, and one font database. [`GifWriter::write_frame`] holds one
    /// raster frame; [`GifWriter::write_frames`] holds at most one batch of frames.
    pub struct GifWriter {
        /// Target path, published by rename in [`GifWriter::finish`].
        path: PathBuf,
        /// Temporary sibling file until the first frame creates the encoder.
        file: Option<tempfile::NamedTempFile>,
        /// Encoder, created with the canvas size of the first frame.
        encoder: Option<gif::Encoder<Sink>>,
        /// SVG size and raster size of the first frame.
        size: Option<((u32, u32), (u16, u16))>,
        /// Validated options.
        options: GifOptions,
        /// Stored delay in hundredths of a second.
        delay_centiseconds: u16,
        /// SVG parser options with the system fonts, loaded once.
        parser: usvg::Options<'static>,
        /// Written frames.
        frames: usize,
        /// Summed counts of the frames.
        counts: (usize, usize),
    }

    impl GifWriter {
        /// Validate `frames_per_second` (finite, positive) and `options`, check that the parent
        /// folder exists, and open a temporary sibling file of `path`. The canvas size comes from
        /// the first frame.
        ///
        /// The resolved delay, `options.frame_delay_milliseconds` or else
        /// `round_ties_even(1000 / frames_per_second)` milliseconds, must be at most 655350 ms,
        /// because the GIF delay field holds 16 bits of hundredths; a rate below about 0.0015
        /// frames per second exceeds it.
        ///
        /// Errors: an input error with the DesignOptPy message "GIF delay must be positive,
        /// finite, and at most 655350 milliseconds" for a delay out of range, another input error
        /// for other invalid options or a missing parent folder, and an I/O error when the
        /// temporary file cannot be created.
        pub fn create(
            path: impl AsRef<Path>,
            frames_per_second: f64,
            options: &GifOptions,
        ) -> Result<Self> {
            let path = path.as_ref().to_path_buf();
            if !frames_per_second.is_finite() || frames_per_second <= 0.0 {
                return Err(invalid("frames_per_second must be finite and positive"));
            }
            options.validate()?;
            let delay = options
                .frame_delay_milliseconds
                .unwrap_or_else(|| (1000.0 / frames_per_second).round_ties_even());
            if !(delay.is_finite() && delay > 0.0 && delay <= MAX_DELAY_MILLISECONDS) {
                return Err(invalid(
                    "GIF delay must be positive, finite, and at most 655350 milliseconds",
                ));
            }
            let parent = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            if !parent.is_dir() {
                return Err(DesignOptError::InvalidInput(format!(
                    "parent folder {} of a GIF file does not exist",
                    parent.display()
                )));
            }
            let file = tempfile::Builder::new()
                .prefix(".designopt-gif-")
                .tempfile_in(parent)
                .map_err(|error| io_error("stage GIF file", &path, error))?;
            let mut parser = usvg::Options::default();
            parser.fontdb_mut().load_system_fonts();
            Ok(Self {
                path,
                file: Some(file),
                encoder: None,
                size: None,
                options: options.clone(),
                delay_centiseconds: (delay / 10.0).floor() as u16,
                parser,
                frames: 0,
                counts: (0, 0),
            })
        }

        /// Rasterize, quantize, and write one frame on the calling thread before returning.
        ///
        /// The SVG is rendered on white at `ceil(width * scale)` by `ceil(height * scale)` pixels,
        /// quantized to at most 256 colors, and written with the delay of the writer.
        /// [`GifWriter::write_frames`] does the same work for many frames on several threads.
        ///
        /// Errors: an input error when the frame is not a generated SVG document, has another root
        /// size than the first frame, or needs a raster side above 16384 pixels or more than
        /// 16,777,216 pixels; an I/O error, naming the zero-based frame index, when parsing,
        /// rendering, or encoding fails.
        pub fn write_frame(&mut self, plot: &SvgPlot) -> Result<()> {
            let index = self.frames;
            let (shape, raster) = frame_size(plot, index, self.options.scale)?;
            self.check_size(shape)?;
            let pixels = rasterize(
                plot,
                index,
                raster,
                self.options.scale,
                self.options.quantization_speed,
                &self.parser,
            )?;
            self.encode(shape, raster, pixels, (plot.plotted, plot.skipped))
        }

        /// Build, rasterize, quantize, and write `count` frames on `GifOptions::workers` threads.
        ///
        /// Inputs: `count`, the number of frames to add (zero adds none), and `render`, which
        /// returns the SVG of frame `k` of this call for each `k` in `0..count`. `render` must be
        /// safe to call from several threads at once (`Fn + Sync`). A renderer that is not, such
        /// as one that changes its own state, gives its frames to [`GifWriter::write_frame`].
        /// Output: `Ok(())` after the frames are written in the order of `k`.
        ///
        /// Behavior: with one worker, the method calls `render(k)` and [`GifWriter::write_frame`]
        /// for each `k` in turn on the calling thread. With `n` workers, it takes the frames in
        /// batches of `4 n` frames. The threads build, rasterize, and quantize the frames of one
        /// batch (`designopt_core::parallel::map_ordered`). Then the calling thread checks them
        /// and writes them in frame order, and the next batch starts.
        ///
        /// Theory: each frame depends only on its index, and the SVG renderer and the NeuQuant
        /// quantizer are deterministic, so a frame has the same pixels and palette on every thread.
        /// The encoder receives the frames in frame order. The file is therefore byte-identical for
        /// every worker count; only the time changes. This property is called determinism under
        /// scheduling. The batches bound the memory: at most one batch of quantized frames (one
        /// byte per pixel) and, per thread, one frame in work (its SVG text, its parsed tree, and
        /// its RGBA raster of four bytes per pixel), whatever `count` is. A batch ends with its
        /// slowest frame, so threads can wait at the end of a batch. Frames of similar cost, such
        /// as the views of one turn, keep this wait short.
        ///
        /// Errors: the error of the first frame in frame order that fails, as a plain loop of
        /// `render` and [`GifWriter::write_frame`] returns it; a message names the position of
        /// the frame in the file. With several workers, `render` can run for later frames of the
        /// same batch before the error returns; their results are dropped. A panic in `render`
        /// reaches the caller when its batch ends.
        pub fn write_frames<F>(&mut self, count: usize, render: F) -> Result<()>
        where
            F: Fn(usize) -> Result<SvgPlot> + Sync,
        {
            let workers = self.options.workers;
            if workers.is_serial() {
                for k in 0..count {
                    self.write_frame(&render(k)?)?;
                }
                return Ok(());
            }
            let batch_size = workers.get().saturating_mul(FRAMES_PER_THREAD);
            let (scale, speed) = (self.options.scale, self.options.quantization_speed);
            let mut start = 0;
            while start < count {
                let batch: Vec<usize> =
                    (start..count.min(start.saturating_add(batch_size))).collect();
                // Position in the file of frame `start`, for the error messages.
                let first = self.frames;
                let parser = &self.parser;
                // An error of `render`, of the SVG size, or of the raster limits stops the work of
                // a frame at once; a parse or allocation error waits in `BuiltFrame::pixels`.
                let built = map_ordered(workers, &batch, |_, &k| -> Result<BuiltFrame> {
                    let index = first + (k - start);
                    let plot = render(k)?;
                    let (shape, raster) = frame_size(&plot, index, scale)?;
                    Ok(BuiltFrame {
                        shape,
                        raster,
                        counts: (plot.plotted, plot.skipped),
                        pixels: rasterize(&plot, index, raster, scale, speed, parser),
                    })
                });
                // Frame order and the check order of `write_frame`: the frame errors, the size of
                // the first frame, the parse errors, then the encoder.
                for frame in built {
                    let frame = frame?;
                    self.check_size(frame.shape)?;
                    self.encode(frame.shape, frame.raster, frame.pixels?, frame.counts)?;
                }
                start += batch.len();
            }
            Ok(())
        }

        /// Check that the next frame has the root size of the first frame.
        ///
        /// Errors: an input error "frame {k} is {w}x{h} pixels; GIF frames need one size", with
        /// the position `k` of the next frame in the file.
        fn check_size(&self, shape: (u32, u32)) -> Result<()> {
            match self.size {
                Some((first, _)) if first != shape => Err(invalid(&format!(
                    "frame {} is {}x{} pixels; GIF frames need one size",
                    self.frames, shape.0, shape.1
                ))),
                _ => Ok(()),
            }
        }

        /// Write one quantized frame with the delay of the writer, and add its counts.
        ///
        /// The first frame creates the encoder with its raster size, the repeat rule, and the
        /// comment. Errors: an I/O error, naming the position of the frame, when encoding fails.
        fn encode(
            &mut self,
            shape: (u32, u32),
            raster: (u16, u16),
            mut frame: gif::Frame<'static>,
            counts: (usize, usize),
        ) -> Result<()> {
            let index = self.frames;
            frame.delay = self.delay_centiseconds;
            if self.encoder.is_none() {
                let file = self
                    .file
                    .take()
                    .ok_or_else(|| DesignOptError::Io("GIF file is already finished".into()))?;
                let mut encoder = gif::Encoder::new(BufWriter::new(file), raster.0, raster.1, &[])
                    .map_err(|error| {
                        DesignOptError::Io(format!("encode GIF frame {index}: {error}"))
                    })?;
                let repeat = if self.options.loop_count == 0 {
                    gif::Repeat::Infinite
                } else {
                    gif::Repeat::Finite(self.options.loop_count)
                };
                encoder.set_repeat(repeat).map_err(|error| {
                    DesignOptError::Io(format!("encode GIF frame {index}: {error}"))
                })?;
                if let Some(comment) = &self.options.comment {
                    let chunks: Vec<&[u8]> = comment.as_bytes().chunks(255).collect();
                    encoder
                        .write_raw_extension(gif::Extension::Comment.into(), &chunks)
                        .map_err(|error| {
                            DesignOptError::Io(format!("encode GIF frame {index}: {error}"))
                        })?;
                }
                self.encoder = Some(encoder);
                self.size = Some((shape, raster));
            }
            let encoder = self
                .encoder
                .as_mut()
                .expect("the first frame created the encoder");
            encoder.write_frame(&frame).map_err(|error| {
                DesignOptError::Io(format!("encode GIF frame {index}: {error}"))
            })?;
            self.frames += 1;
            self.counts.0 = self.counts.0.saturating_add(counts.0);
            self.counts.1 = self.counts.1.saturating_add(counts.1);
            Ok(())
        }

        /// Finish the file and publish it at the target path by rename.
        ///
        /// Errors: an input error for zero frames; an I/O error when the trailer or the rename
        /// fails. Dropping a writer without `finish` removes the temporary file and keeps an
        /// existing file at the target path.
        pub fn finish(self) -> Result<GifSummary> {
            let Some(encoder) = self.encoder else {
                return Err(invalid("GIF export needs at least one frame"));
            };
            let ((_, raster), path) = (self.size.expect("the first frame set the size"), self.path);
            let buffered = encoder
                .into_inner()
                .map_err(|error| io_error("finish GIF file", &path, error))?;
            let mut file = buffered
                .into_inner()
                .map_err(|error| io_error("finish GIF file", &path, error.error()))?;
            file.flush()
                .map_err(|error| io_error("finish GIF file", &path, error))?;
            crate::persist_staged(file, &path)
                .map_err(|error| io_error("publish GIF file", &path, error))?;
            Ok(GifSummary {
                path,
                frame_count: self.frames,
                width: raster.0,
                height: raster.1,
                delay_centiseconds: self.delay_centiseconds,
                font_faces: self.parser.fontdb.len(),
                plotted: self.counts.0,
                skipped: self.counts.1,
            })
        }
    }

    /// Render frames `0..frame_count` with `render` and write them as one GIF file in frame order.
    ///
    /// Inputs: the target `path` (its folder must exist), the number of frames (at least one), the
    /// frame rate of the default delay, the GIF options, and the render closure, which is called
    /// only after every check of [`GifWriter::create`] has passed. `options.workers` threads
    /// build, rasterize, and quantize the frames in batches ([`GifWriter::write_frames`]), so
    /// `render` must be safe to call from several threads at once (`Fn + Sync`); a renderer that
    /// is not writes its frames through [`GifWriter::write_frame`].
    /// Output: the [`GifSummary`] of the published file. The file is byte-identical for every
    /// worker count.
    ///
    /// Errors: an input error for zero frames and the errors of [`GifWriter`] and of `render`, for
    /// the first frame in frame order that fails. A failed export keeps an existing file at
    /// `path` and removes the temporary file.
    pub fn write_gif<F>(
        path: impl AsRef<Path>,
        frame_count: usize,
        frames_per_second: f64,
        options: &GifOptions,
        render: F,
    ) -> Result<GifSummary>
    where
        F: Fn(usize) -> Result<SvgPlot> + Sync,
    {
        if frame_count == 0 {
            return Err(invalid("GIF export needs at least one frame"));
        }
        let mut writer = GifWriter::create(path, frames_per_second, options)?;
        writer.write_frames(frame_count, render)?;
        writer.finish()
    }
}
