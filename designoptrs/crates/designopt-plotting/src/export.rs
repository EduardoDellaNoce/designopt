//! Saved figure formats and, with the `figure-export` feature, PNG copies of SVG figures.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

/// One file format of a saved figure.
///
/// Scalable Vector Graphics (SVG) is the default, because every figure of this crate is an SVG document. With the
/// Cargo feature `figure-export`, `FigureExporter::write_png` writes a Portable Network Graphics (PNG) copy.
/// [`png_raster_size`] works in every build, so a caller can check a figure size before it draws.
///
/// Rasterization samples the vector figure on a pixel grid. `resvg` parses the SVG text into a `usvg` tree, lays out
/// its text with the bundled CMU Serif faces (the system fonts serve other characters), and paints the tree with
/// antialiasing at `scale` raster pixels per SVG pixel. A larger scale keeps thin lines and small text readable, at a
/// quadratic cost in memory. An opaque white background makes the premultiplied pixels equal to plain RGBA values, so
/// the PNG stores the colors of the figure.
///
/// No build writes a Portable Document Format (PDF) copy. The vector converter `svg2pdf` converts the `usvg` parse
/// tree, and no released `svg2pdf` reads the `usvg` 0.50 tree of the `resvg` 0.50 renderer of this crate (the newest
/// `svg2pdf`, 0.13, reads `usvg` 0.45). A second `usvg` and `resvg` stack would load a second font database and could
/// lay out the text of a PNG and a PDF of one figure differently, so the crate keeps one stack.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FigureFormat {
    /// Scalable Vector Graphics, the native format of the figures. Always available.
    #[default]
    Svg,
    /// Portable Network Graphics, a raster copy of the SVG. Available with the Cargo feature `figure-export`.
    Png,
    /// Portable Document Format, a vector copy of the SVG. Not available in any build (see [`FigureFormat`]).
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

    /// Return the format that a name selects under the rule of [`designopt_core::choice_names`], or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["svg", "png", "pdf"]) {
            Some("svg") => Some(Self::Svg),
            Some("png") => Some(Self::Png),
            Some("pdf") => Some(Self::Pdf),
            _ => None,
        }
    }

    /// Return whether this build can write the format: SVG always, PNG with the Cargo feature `figure-export`, and
    /// PDF never (see [`FigureFormat`]).
    pub const fn is_available(self) -> bool {
        match self {
            Self::Svg => true,
            Self::Png => cfg!(feature = "figure-export"),
            Self::Pdf => false,
        }
    }
}

/// Largest raster width of a PNG copy, in pixels: `i32::MAX / 4`, the row limit of the `tiny-skia` pixmap.
const MAX_WIDTH: u64 = (i32::MAX / 4) as u64;
/// Largest raster height of a PNG copy, in pixels: `2^31 - 1`, the limit of the PNG header.
const MAX_HEIGHT: u64 = i32::MAX as u64;
/// Largest RGBA buffer of a raster, in bytes: `isize::MAX`, the largest Rust allocation.
const MAX_BYTES: u64 = isize::MAX as u64;
/// Range of the shorter raster side at the default scale, in pixels.
#[cfg(any(feature = "figure-export", feature = "gif-export"))]
const DEFAULT_SHORT_SIDE: [f64; 2] = [600.0, 1000.0];

/// Reject a raster scale that is not finite and positive: `InvalidInput("{what} scale must be finite and
/// positive")`; `Ok(())` otherwise.
pub(crate) fn check_scale(scale: f64, what: &str) -> crate::Result<()> {
    if scale.is_finite() && scale > 0.0 {
        Ok(())
    } else {
        Err(crate::invalid(&format!(
            "{what} scale must be finite and positive"
        )))
    }
}

/// Return the default raster scale of an SVG figure of `size` pixels: `preferred` when the shorter raster side
/// `ceil(min(size) * preferred)` is 600 to 1000 pixels, otherwise the scale that puts the shorter side at the
/// nearer of these bounds.
///
/// A fixed scale gives a small figure a coarse copy and a large figure a needlessly large one. The range keeps
/// thin lines and small text readable on a screen and the file size moderate. A zero side gives `preferred`,
/// which the raster check then rejects.
#[cfg(any(feature = "figure-export", feature = "gif-export"))]
pub(crate) fn default_scale(size: [u32; 2], preferred: f64) -> f64 {
    let short = f64::from(size[0].min(size[1]));
    if short == 0.0 {
        return preferred;
    }
    let [low, high] = DEFAULT_SHORT_SIDE;
    let side = (short * preferred).ceil();
    if side < low {
        low / short
    } else if side > high {
        // The quotient can round up by one unit in the last place; the side must stay at the bound.
        let mut scale = high / short;
        while (short * scale).ceil() > high {
            scale = scale.next_down();
        }
        scale
    } else {
        preferred
    }
}

/// Return the raster size `[ceil(width * scale), ceil(height * scale)]` of a PNG copy of an SVG figure.
///
/// `size` is the SVG `[width, height]` in pixels; `scale` is raster pixels per SVG pixel, finite and positive. Use
/// it to check a figure size before a long computation draws the figure. `FigureExporter::write_png` makes the
/// same check, so the two cannot disagree. It works in every build, because it needs no renderer.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for a `scale` that is not finite and positive, or for a raster beyond
/// the limits of the renderer and the file format: a zero side, a width above 536,870,911 pixels (`tiny-skia`), a
/// height above 2,147,483,647 pixels (PNG), or more than `isize::MAX` bytes of 8-bit RGBA. Memory is checked only
/// when the copy is written.
pub fn png_raster_size(size: [u32; 2], scale: f64) -> crate::Result<[u32; 2]> {
    check_scale(scale, "PNG")?;
    let raster = size.map(|side| (f64::from(side) * scale).ceil());
    let fits = raster[0] >= 1.0
        && raster[1] >= 1.0
        && raster[0] <= MAX_WIDTH as f64
        && raster[1] <= MAX_HEIGHT as f64
        && 4.0 * raster[0] * raster[1] <= MAX_BYTES as f64;
    if !fits {
        return Err(crate::invalid(&format!(
            "a PNG copy of {}x{} pixels exceeds the raster limits: a width of 1 to 536870911, a height of 1 to \
             2147483647, and at most isize::MAX bytes of RGBA",
            raster[0], raster[1]
        )));
    }
    // Both sides are at most 2^31 - 1, so they fit u32.
    Ok(raster.map(|side| side as u32))
}

/// Return an opaque white `tiny-skia` pixmap of `raster` pixels, or an error when memory for it is not available.
///
/// The buffer is reserved with `try_reserve_exact`, so a raster too large for the memory of the machine gives an
/// error and not an aborted process.
#[cfg(any(feature = "figure-export", feature = "gif-export"))]
pub(crate) fn white_pixmap(raster: [u32; 2]) -> Option<resvg::tiny_skia::Pixmap> {
    use resvg::tiny_skia;
    let size = tiny_skia::IntSize::from_wh(raster[0], raster[1])?;
    let length = usize::try_from(u64::from(raster[0]) * u64::from(raster[1]) * 4).ok()?;
    let mut data = Vec::new();
    data.try_reserve_exact(length).ok()?;
    // Opaque white, premultiplied: every channel 255.
    data.resize(length, 255);
    tiny_skia::Pixmap::from_vec(data, size)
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

    /// Writer of PNG copies of SVG figures, with the bundled CMU Serif faces and the system fonts loaded once.
    ///
    /// Create one exporter and reuse it for every figure of a run: loading the system fonts takes far longer than
    /// rendering one figure.
    pub struct FigureExporter {
        /// SVG parser options with the bundled faces and the system fonts.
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
        /// Return an exporter with the bundled CMU Serif Roman and Italic faces and the system fonts of this machine.
        ///
        /// Text uses the font stack of the figure style, so it draws in the bundled CMU Serif on every machine. The
        /// system fonts serve only the characters that CMU Serif does not have.
        pub fn new() -> Self {
            let mut parser = usvg::Options::default();
            crate::fonts::register_faces(parser.fontdb_mut());
            parser.fontdb_mut().load_system_fonts();
            Self { parser }
        }

        /// Return the number of font faces available to the renderer: the two bundled faces and the system fonts.
        pub fn font_faces(&self) -> usize {
            self.parser.fontdb.len()
        }

        /// Rasterize `plot` on white and write it as a PNG file at `path`; return the raster `[width, height]`.
        ///
        /// `scale` is raster pixels per SVG pixel, finite and positive, for example 1.5 for 150 raster pixels per
        /// 100 SVG pixels; the function writes exactly this scale. `None` takes 2 raster pixels per SVG pixel when
        /// the shorter side of the copy is then 600 to 1000 pixels, and otherwise the scale that puts the shorter
        /// side at the nearer of these bounds. The file has `ceil(width * scale)` by `ceil(height * scale)` opaque
        /// 8-bit RGBA pixels. The parent folder of `path` must exist. The file is written as [`SvgPlot::write`]
        /// writes, so a failed export keeps an existing file at `path`.
        ///
        /// # Errors
        ///
        /// - [`DesignOptError::InvalidInput`] for a `scale` that is not finite and positive, for a plot that is not
        ///   a generated SVG document ([`SvgPlot::size`]), and for a raster beyond the limits of
        ///   [`crate::png_raster_size`].
        /// - [`DesignOptError::Io`], naming the path, when the memory for the raster is not available, or when the
        ///   SVG cannot be parsed or the PNG cannot be encoded or written.
        /// - [`DesignOptError::Io`] ("the renderer panicked") when `resvg` or `tiny-skia` panics. No file is
        ///   written, and the panic hook still prints the message to standard error. The figures of this crate
        ///   keep their drawn coordinates near the canvas, which removes the known cause of such a panic (see
        ///   [`crate::SvgPlot`]); the error covers a document from elsewhere and other renderer defects.
        pub fn write_png(
            &self,
            plot: &SvgPlot,
            path: impl AsRef<Path>,
            scale: Option<f64>,
        ) -> Result<[u32; 2]> {
            let path = path.as_ref();
            let size = plot.size()?;
            let scale = scale.unwrap_or_else(|| super::default_scale(size, 2.0));
            let raster = super::png_raster_size(size, scale)?;
            let io = |action: &str, error: &dyn std::fmt::Display| {
                DesignOptError::Io(format!("{action} {}: {error}", path.display()))
            };
            // A panic of the renderer becomes an error of this file, so one failed copy does not stop the caller.
            // The closure only reads the plot and the font database, and it owns the tree and the pixmap, which a
            // panic drops: no state that the exporter keeps is left half changed (hence `AssertUnwindSafe`).
            let rendered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // The raster takes signs with a heavier rule (see `fonts::weight_signs`).
                let svg = crate::fonts::weight_signs(plot.svg.clone());
                let tree = usvg::Tree::from_str(&svg, &self.parser)
                    .map_err(|error| io("parse the SVG of PNG file", &error))?;
                // An opaque white background makes the premultiplied pixels equal plain RGBA values.
                let mut pixmap = super::white_pixmap(raster).ok_or_else(|| {
                    io(
                        "allocate PNG file",
                        &format!("no memory for {}x{} pixels", raster[0], raster[1]),
                    )
                })?;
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
            crate::persist_staged(temporary, path)
                .map_err(|error| io("publish PNG file", &error))?;
            Ok(raster)
        }
    }
}
