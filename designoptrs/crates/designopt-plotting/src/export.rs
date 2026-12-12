//! Saved figure formats and, with the `figure-export` feature, PNG copies of SVG figures.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

/// One file format of a saved figure.
///
/// Scalable Vector Graphics (SVG) is the default, because every figure of this crate is an SVG document. With the
/// Cargo feature `figure-export`, `FigureExporter::write_png` writes a Portable Network Graphics (PNG) copy.
/// [`png_raster_size`] and [`png_fitting_scale`] work in every build, so a caller can check or fit a figure size
/// before it draws.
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

/// Return the raster size `[ceil(width * scale), ceil(height * scale)]` of a PNG copy of an SVG figure.
///
/// `size` is the SVG `[width, height]` in pixels; `scale` is raster pixels per SVG pixel, finite in `(0, 8]`. Use it
/// to check a figure size before a long computation draws the figure. `FigureExporter::write_png` makes the same
/// check, so the two cannot disagree. It works in every build, because it needs no renderer.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for a `scale` outside `(0, 8]`, or for a raster with a zero side, a side
/// above 16384 pixels, or an area above 16,777,216 pixels (64 MiB of 8-bit RGBA).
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

/// Return the largest PNG scale, up to `scale`, at which a copy of an SVG figure of `size` holds the raster limits
/// and an optional cap on its width.
///
/// `size` is the SVG `[width, height]` in pixels (for example [`crate::SvgPlot::size`]); `scale` is the requested
/// raster pixels per SVG pixel, finite in `(0, 8]`. `max_width` caps the raster width in pixels, for example 1920
/// for a copy that fits the width of a common screen; `None` applies only the raster limits. The result is `scale`
/// itself when [`png_raster_size`] accepts it and the width is within `max_width`, so a figure that fits keeps the
/// requested resolution. Otherwise it is the largest multiple of 0.01 below `scale` that fits both.
///
/// The cap acts on the width only: a reader scrolls a tall copy, such as a single-column stack of panels, but
/// scales down a copy wider than the screen, which loses the resolution that a larger scale bought.
///
/// Tradeoff: a capped copy has fewer raster pixels per SVG pixel than a small figure, so its thin lines and small
/// text are coarser when zoomed. The cap keeps large figures from growing without bound. For example, a 2560 x 1795
/// figure at scale 2 needs 5120 x 3590 = 18,380,800 pixels; without a cap, the result 1.91 gives a 4890 x 3429 copy
/// of 16,767,810 pixels. The result can be below 1 for a very large figure; the copy then has fewer raster pixels
/// than the SVG has pixels.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for a `scale` outside `(0, 8]`, a `max_width` of 0, or when no multiple
/// of 0.01 fits: for a zero side, a side above 1,638,400 pixels (or a width above `100 * max_width`), or an area
/// above about 1.7 * 10^11 pixels. No figure of this crate is that large: a figure grid holds at most 64 panels of
/// at most 8192 x 8192 pixels.
///
/// # Notes
///
/// The raster sides `ceil(width * s)` and `ceil(height * s)` never decrease when `s` grows, so a smaller scale fits
/// whenever a larger one fits. The search tries the multiples of 0.01 from `scale` down, at most 800 checks, and
/// returns the first one that fits, which is therefore the largest. The closed-form bounds
/// `sqrt(16777216 / (width * height))` and `16384 / max(width, height)` ignore the round-up of each side, so the
/// check of [`png_raster_size`] decides each candidate exactly. A multiple of 0.01 prints exactly with two decimals,
/// so a message can state the scale of the copy.
pub fn png_fitting_scale(size: [u32; 2], scale: f64, max_width: Option<u32>) -> crate::Result<f64> {
    check_png_scale(scale)?;
    if max_width == Some(0) {
        return Err(crate::invalid("the PNG width cap must be positive"));
    }
    let fits = |candidate: f64| {
        png_raster_size(size, candidate)
            .is_ok_and(|raster| max_width.is_none_or(|cap| raster[0] <= cap))
    };
    if fits(scale) {
        return Ok(scale);
    }
    // The hundredths from the requested scale down; `scale` is at most 8, so at most 800 candidates.
    let hundredths = (scale * 100.0).floor() as u32;
    (1..=hundredths)
        .rev()
        .map(|hundredth| f64::from(hundredth) / 100.0)
        .find(|&candidate| fits(candidate))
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

        /// Rasterize `plot` on white at `scale` raster pixels per SVG pixel and write it as a PNG file at `path`.
        ///
        /// `scale` is finite in `(0, 8]`, for example 1.5 for 150 raster pixels per 100 SVG pixels; the function
        /// writes exactly this scale, and [`crate::png_fitting_scale`] chooses a smaller one for a figure beyond the
        /// raster limits. The file has `ceil(width * scale)` by `ceil(height * scale)` opaque 8-bit RGBA pixels. The
        /// parent folder of `path` must exist. The file is written as [`SvgPlot::write`] writes, so a failed export
        /// keeps an existing file at `path`.
        ///
        /// # Errors
        ///
        /// - [`DesignOptError::InvalidInput`] for a `scale` outside `(0, 8]`, for a plot that is not a generated
        ///   SVG document ([`SvgPlot::size`]), and for a raster beyond the limits of [`crate::png_raster_size`].
        /// - [`DesignOptError::Io`], naming the path, when the SVG cannot be parsed or the PNG cannot be encoded or
        ///   written.
        /// - [`DesignOptError::Io`] ("the renderer panicked") when `resvg` or `tiny-skia` panics. No file is
        ///   written, and the panic hook still prints the message to standard error. The figures of this crate
        ///   keep their drawn coordinates near the canvas, which removes the known cause of such a panic (see
        ///   [`crate::SvgPlot`]); the error covers a document from elsewhere and other renderer defects.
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
                // The raster takes signs with a heavier rule (see `fonts::weight_signs`).
                let svg = crate::fonts::weight_signs(plot.svg.clone());
                let tree = usvg::Tree::from_str(&svg, &self.parser)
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
