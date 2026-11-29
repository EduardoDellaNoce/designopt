//! Saved figure formats and, with the Cargo feature `figure-export`, raster copies of SVG figures.
//!
//! Behavior: [`FigureFormat`] names the three formats of a saved figure with the shared DesignOptPy names `svg`,
//! `png`, and `pdf`, and [`FigureFormat::is_available`] states which of them this build can write. Scalable Vector
//! Graphics (SVG), the native format of every figure of this crate, is always available. With the feature
//! `figure-export`, `FigureExporter::write_png` rasterizes a [`crate::SvgPlot`] on white and publishes a Portable Network
//! Graphics (PNG) file. [`png_raster_size`] gives the raster size of a PNG copy, or the error of a copy beyond the
//! raster limits, in every build, so a caller can check a figure size before it draws. [`png_fitting_scale`] gives
//! the largest scale, up to a requested one, at which a copy holds those limits, so a caller can write a large figure
//! at a lower resolution instead of failing. No build writes a Portable
//! Document Format (PDF) file: the vector converter `svg2pdf` converts the parse tree of the `usvg` crate, and no
//! released `svg2pdf` reads the `usvg` 0.50 tree of the `resvg` 0.50 renderer that this crate uses (the newest
//! `svg2pdf`, 0.13, reads `usvg` 0.45). A second `usvg` and `resvg` stack would load a second font database and could
//! lay out the text of a PNG and a PDF of one figure differently, so the crate keeps one stack, and `pdf` stays a
//! known name that [`FigureFormat::is_available`] reports as unavailable.
//!
//! Theory: rasterization samples the vector figure on a pixel grid. `resvg` parses the SVG text into a `usvg` tree,
//! lays out its text with the system fonts, and paints the tree with antialiasing into a `tiny-skia` pixmap at
//! `scale` raster pixels per SVG pixel. A larger scale gives more pixels per line and letter, so thin lines and small
//! text stay readable, at a quadratic cost in memory. An opaque white background makes the premultiplied pixels of
//! the pixmap equal to plain RGBA values, so the PNG encoder stores the colors of the figure.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

/// One file format of a saved figure, with the shared DesignOptPy name.
///
/// DesignOptPy `FigureFormat` is the literal type `"png" | "pdf" | "svg"`. Here SVG is the default, because every
/// figure of this crate is an SVG document; PNG and PDF are copies of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FigureFormat {
    /// Scalable Vector Graphics, the native format of the figures. Always available.
    #[default]
    Svg,
    /// Portable Network Graphics, a raster copy of the SVG. Available with the Cargo feature `figure-export`.
    Png,
    /// Portable Document Format, a vector copy of the SVG. Not available in any build (see the module documentation).
    Pdf,
}

impl FigureFormat {
    /// Every format, in the order `svg`, `png`, `pdf`.
    pub const ALL: [Self; 3] = [Self::Svg, Self::Png, Self::Pdf];

    /// Return the shared name, which is also the file extension: `"svg"`, `"png"`, or `"pdf"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Svg => "svg",
            Self::Png => "png",
            Self::Pdf => "pdf",
        }
    }

    /// Return the format that a name selects under the choice-name rule of `designopt_core::choice_names` or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["svg", "png", "pdf"]) {
            Some("svg") => Some(Self::Svg),
            Some("png") => Some(Self::Png),
            Some("pdf") => Some(Self::Pdf),
            _ => None,
        }
    }

    /// Return whether this build can write the format: SVG always, PNG with the Cargo feature `figure-export`, and
    /// PDF never, because no PDF converter matches the SVG parser of the crate (see the module documentation).
    pub const fn is_available(self) -> bool {
        match self {
            Self::Svg => true,
            Self::Png => cfg!(feature = "figure-export"),
            Self::Pdf => false,
        }
    }
}

/// Largest raster side of a PNG copy, in pixels (the limit of the GIF frames).
const MAX_SIDE: u64 = 16_384;
/// Largest raster area of a PNG copy, in pixels: 64 MiB of RGBA (the limit of the GIF frames).
const MAX_PIXELS: u64 = 16_777_216;

/// Reject a PNG scale outside `(0, 8]`: `InvalidInput("png scale must be finite in (0, 8]")` for a scale that is
/// not finite, not positive, or above 8 raster pixels per SVG pixel; `Ok(())` otherwise.
fn check_png_scale(scale: f64) -> crate::Result<()> {
    if scale.is_finite() && scale > 0.0 && scale <= 8.0 {
        Ok(())
    } else {
        Err(crate::invalid("png scale must be finite in (0, 8]"))
    }
}

/// Return the raster size of a PNG copy of an SVG figure, or the error of `FigureExporter::write_png` for a copy
/// beyond the raster limits.
///
/// Use it to check a figure size before a long computation draws the figure. `FigureExporter::write_png` checks
/// each figure here, so the two cannot disagree. The function is compiled in every build, because it needs no
/// renderer.
///
/// Inputs: `size`, the SVG `[width, height]` in pixels; `scale`, raster pixels per SVG pixel, finite in `(0, 8]`.
/// Output: `[ceil(width * scale), ceil(height * scale)]`, each side 1 to 16384 pixels and the area at most
/// 16,777,216 pixels (64 MiB of 8-bit RGBA).
/// Errors (`InvalidInput`): `png scale must be finite in (0, 8]`; `a PNG copy of {w}x{h} pixels exceeds the raster
/// limits: each side at most 16384 and the area at most 16777216 pixels` for a zero side or a copy beyond the limits.
pub fn png_raster_size(size: [u32; 2], scale: f64) -> crate::Result<[u32; 2]> {
    check_png_scale(scale)?;
    let raster = size.map(|side| (f64::from(side) * scale).ceil() as u64);
    if raster.contains(&0)
        || raster.iter().any(|side| *side > MAX_SIDE)
        || raster[0] * raster[1] > MAX_PIXELS
    {
        return Err(crate::invalid(&format!(
            "a PNG copy of {}x{} pixels exceeds the raster limits: each side at most 16384 and the area at most 16777216 pixels",
            raster[0], raster[1]
        )));
    }
    // Both sides are at most 16384, so they fit u32.
    Ok(raster.map(|side| side as u32))
}

/// Return the largest PNG scale, up to `scale`, at which a copy of an SVG figure of `size` holds the raster limits.
///
/// Behavior: when [`png_raster_size`] accepts `scale`, the function returns `scale` unchanged, so a figure that
/// fits keeps the requested resolution. Otherwise it returns the largest multiple of 0.01 below `scale` that
/// [`png_raster_size`] accepts. For example, a 2560 x 1795 figure at scale 2 needs 5120 x 3590 = 18,380,800 pixels;
/// the function returns 1.91, which gives a 4890 x 3429 copy of 16,767,810 pixels. The result can be below 1 for a
/// very large figure; the copy then has fewer raster pixels than the SVG has pixels.
///
/// Theory: the raster sides `ceil(width * s)` and `ceil(height * s)` never decrease when the scale `s` grows, so a
/// smaller scale fits whenever a larger one fits. The function tries the multiples of 0.01 from the requested scale
/// down and returns the first one that fits, which is therefore the largest. The area limit bounds the result by
/// `sqrt(16777216 / (width * height))` and the side limit by `16384 / max(width, height)`. The round-up of each side
/// to whole pixels can push a scale just below these bounds over the limits, so the check of [`png_raster_size`]
/// decides each candidate exactly. A multiple of
/// 0.01 prints exactly with two decimals, so a message can state the scale of the copy. The search takes at most
/// 800 checks, because `scale` is at most 8.
///
/// Inputs: `size`, the SVG `[width, height]` in pixels (for example [`crate::SvgPlot::size`]); `scale`, the
/// requested raster pixels per SVG pixel, finite in `(0, 8]`.
/// Output: `scale` itself, or a multiple of 0.01 in `[0.01, scale)`; [`png_raster_size`] accepts the result.
/// Errors (`InvalidInput`): `png scale must be finite in (0, 8]`; `a {w}x{h} figure has no PNG copy within the
/// raster limits at a scale of at least 0.01` when no multiple of 0.01 fits: for a zero side, a side above
/// 1,638,400 pixels, or an area above about 1.7 * 10^11 pixels. No figure of this crate is that large: a figure
/// grid holds at most 64 panels of at most 8192 x 8192 pixels.
pub fn png_fitting_scale(size: [u32; 2], scale: f64) -> crate::Result<f64> {
    check_png_scale(scale)?;
    if png_raster_size(size, scale).is_ok() {
        return Ok(scale);
    }
    // The hundredths from the requested scale down; `scale` is at most 8, so at most 800 candidates.
    let hundredths = (scale * 100.0).floor() as u32;
    (1..=hundredths)
        .rev()
        .map(|hundredth| f64::from(hundredth) / 100.0)
        .find(|&candidate| png_raster_size(size, candidate).is_ok())
        .ok_or_else(|| {
            crate::invalid(&format!(
                "a {}x{} figure has no PNG copy within the raster limits at a scale of at least 0.01",
                size[0], size[1]
            ))
        })
}

#[cfg(feature = "figure-export")]
pub use raster::FigureExporter;

/// PNG copies of SVG figures: `resvg` renders, `tiny-skia` encodes.
#[cfg(feature = "figure-export")]
mod raster {
    use crate::{DesignOptError, Result, SvgPlot};
    use resvg::{tiny_skia, usvg};
    use std::io::Write as _;
    use std::path::Path;

    /// Writer of PNG copies of SVG figures, with the system fonts loaded once.
    ///
    /// Create one exporter and reuse it for every figure of a run: loading the system fonts takes far longer than
    /// rendering one figure.
    pub struct FigureExporter {
        /// SVG parser options with the system fonts.
        parser: usvg::Options<'static>,
    }

    impl std::fmt::Debug for FigureExporter {
        /// Write the number of font faces; the font database itself has no `Debug` form.
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter
                .debug_struct("FigureExporter")
                .field("font_faces", &self.font_faces())
                .finish()
        }
    }

    impl Default for FigureExporter {
        /// Return [`FigureExporter::new`].
        fn default() -> Self {
            Self::new()
        }
    }

    impl FigureExporter {
        /// Return an exporter with the system fonts of this machine.
        ///
        /// Text uses the font stack of the figure style. A machine without those fonts renders a substitute font; a
        /// machine without any font renders no text, which [`FigureExporter::font_faces`] reports as zero.
        pub fn new() -> Self {
            let mut parser = usvg::Options::default();
            parser.fontdb_mut().load_system_fonts();
            Self { parser }
        }

        /// Return the number of font faces available to the renderer; zero means that text is not rendered.
        pub fn font_faces(&self) -> usize {
            self.parser.fontdb.len()
        }

        /// Rasterize `plot` on white at `scale` raster pixels per SVG pixel and publish it as a PNG file at `path`.
        ///
        /// Inputs: `plot`, a generated SVG document of this crate with numeric root `width` and `height`; `path`,
        /// the target file, whose parent folder must exist; `scale`, finite in `(0, 8]`, for example 1.5 for
        /// 150 raster pixels per 100 SVG pixels.
        /// Output: a PNG file of `ceil(width * scale)` by `ceil(height * scale)` pixels (8-bit RGBA, opaque). The
        /// file is written to a temporary sibling and published by rename, as [`SvgPlot::write`] does, so a failed
        /// export keeps an existing file at `path`.
        /// The function writes exactly the requested scale; [`crate::png_fitting_scale`] chooses a smaller scale for
        /// a figure beyond the raster limits.
        /// Errors: `InvalidInput("png scale must be finite in (0, 8]")`; the `InvalidInput` errors of
        /// [`SvgPlot::size`] for a plot that is not a generated SVG document; `InvalidInput` for a plot that needs a
        /// raster side above 16384 pixels or more than 16,777,216 pixels (the check of [`crate::png_raster_size`]);
        /// `Io`, naming the path, when the SVG cannot be parsed or the PNG cannot be encoded, staged, or published;
        /// and `Io("render PNG file {path}: the renderer panicked: {message}")` when `resvg` or `tiny-skia` panics.
        /// The figures of this crate keep their drawn coordinates near the canvas, which removes the known cause
        /// of such a panic (see [`crate::SvgPlot`]); the error covers a document from elsewhere and any other
        /// defect of the renderer. The panic hook still prints the panic message to standard error, and no file
        /// is written.
        pub fn write_png(&self, plot: &SvgPlot, path: impl AsRef<Path>, scale: f64) -> Result<()> {
            let path = path.as_ref();
            super::check_png_scale(scale)?;
            let raster = super::png_raster_size(plot.size()?, scale)?;
            let io = |action: &str, error: &dyn std::fmt::Display| {
                DesignOptError::Io(format!("{action} {}: {error}", path.display()))
            };
            // A panic of the renderer becomes an error of this file, so one failed copy does not stop the caller.
            // The closure only reads the plot and the font database, and it owns the tree and the pixmap, which a
            // panic drops: no state that the exporter keeps is left half changed (hence `AssertUnwindSafe`).
            let rendered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let tree = usvg::Tree::from_str(&plot.svg, &self.parser)
                    .map_err(|error| io("parse the SVG of PNG file", &error))?;
                let mut pixmap = tiny_skia::Pixmap::new(raster[0], raster[1])
                    .ok_or_else(|| io("allocate PNG file", &"no pixmap of this size"))?;
                // An opaque white background makes the premultiplied pixels equal plain RGBA values.
                pixmap.fill(tiny_skia::Color::WHITE);
                resvg::render(
                    &tree,
                    tiny_skia::Transform::from_scale(scale as f32, scale as f32),
                    &mut pixmap.as_mut(),
                );
                pixmap
                    .encode_png()
                    .map_err(|error| io("encode PNG file", &error))
            }));
            let bytes = match rendered {
                Ok(bytes) => bytes?,
                Err(payload) => {
                    let message = payload
                        .downcast_ref::<&str>()
                        .map(|text| text.to_string())
                        .or_else(|| payload.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "no message".into());
                    return Err(io(
                        "render PNG file",
                        &format!("the renderer panicked: {message}"),
                    ));
                }
            };
            let parent = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let mut temporary = tempfile::Builder::new()
                .prefix(".designopt-png-")
                .tempfile_in(parent)
                .map_err(|error| io("stage PNG file", &error))?;
            temporary
                .write_all(&bytes)
                .map_err(|error| io("write PNG file", &error))?;
            crate::persist_staged(temporary, path).map_err(|error| io("publish PNG file", &error))
        }
    }
}
