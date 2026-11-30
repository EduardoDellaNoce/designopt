//! Show every color palette and both role colormaps of DesignOptRs in two gallery figures.
//! From `designoptrs`: `cargo run -p designopt-examples --bin color_gallery`.
//! A plain run saves `Console Output.txt`, `palettes.svg`, and `colormaps.svg` in a new run folder below `RESULTS`,
//! then opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//!
//! Option: `--number-levels N` (default 64), an integer of at least 2, is the number of levels at which each
//! colormap is sampled. `--help` lists the options.
//!
//! Problem: a figure needs colors for categories (for example the lines of several methods) and color scales for
//! ordered values (for example contours or surfaces). The lesson lists the discrete palettes and the continuous
//! colormaps of DesignOptRs and draws each one, so that a reader can compare them and choose. The palettes are the
//! color roles of the figure style (`designopt_plotting::style`), the IBM palette, the Okabe-Ito palette, and the
//! 18 Tol palettes (`designopt_plotting::palettes`). The colormaps are the two role colormaps of the figure style:
//! `signed` (`style::diverging_color`) and `magnitude` (`style::sequential_color`), each sampled at
//! `k / (N - 1)` for `k = 0, ..., N - 1`. The viridis-family and cmocean maps exist in DesignOptPy only.
//! The positive arm of the signed map is ochre here and purple in DesignOptPy; each gallery shows its own map.
//!
//! The run prints the palette count, each palette with its color count, the colormap count, the usage rule, the
//! role rule of the figure style, and short notes on the color scales. `palettes.svg` (900 x 640 pixels) shows
//! one row of swatches per palette, in two tiles: the non-Tol palettes above and the Tol palettes below. Color `k`
//! of a palette fills `[k + 0.05, k + 0.95] x [row - 0.4, row + 0.4]` with a thin grey edge, and both tiles use the
//! column count of the longest palette. `colormaps.svg` (900 x 300 pixels) shows one bar per colormap of `N`
//! rectangles of width `1 / N`, without edges and with the height 0.8. The lesson writes both SVG documents
//! itself: a swatch figure is a lesson device, and DesignOptPy has no library function for it either. The tile
//! titles name the Rust calls in a monospace font, because they name code.
//!
//! Theory: use a palette for categories and a colormap for ordered values. The IBM, Okabe-Ito, and Tol palettes
//! are designed to stay distinguishable for the common forms of color-vision deficiency. A sequential colormap
//! (`magnitude`) changes in one direction; its lightness falls monotonically, so the order survives grayscale
//! printing. A diverging colormap (`signed`) has a neutral center for values around a reference, such as a zero
//! deficit: its center is the grey `SIGNED_ZERO_COLOR`, and equal magnitudes of both signs have equal lightness.
//! Some Tol palettes use their last color for missing data. The gallery shows each stored color once; it does not
//! simulate color-vision deficiency.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::fmt::Write as _;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::palettes::{
    TolPalette, color_palette_ibm, color_palette_okabe_ito, color_palette_tol,
};
use designopt_plotting::style::{
    BAD_COLOR, FONT_FAMILY, GOOD_COLOR, ITEM_COLORS, NEUTRAL_COLOR, PHASE_COLOR, SIGNED_ZERO_COLOR,
    diverging_color, sequential_color,
};

/// Color counts of the 18 Tol palettes, in the order of `TolPalette::ALL`.
const TOL_COLOR_COUNTS: [usize; 18] = [
    7, 5, 7, 10, 8, 6, 6, 9, 12, 18, 10, 10, 10, 24, 12, 15, 24, 35,
];

/// Thin grey swatch edge, `(0.75, 0.75, 0.75)` in channel fractions.
const EDGE_COLOR: [u8; 3] = [191, 191, 191];

/// One discrete palette of the gallery.
struct PaletteEntry {
    /// `"roles"`, `"ibm"`, `"okabe-ito"`, or `"tol"`.
    family: &'static str,
    /// `"color roles"`, `"IBM"`, `"Okabe-Ito"`, or the Tol palette name.
    name: String,
    /// Colors in stored order, as `[red, green, blue]` bytes; `byte / 255` is the channel fraction.
    colors: Vec<[u8; 3]>,
}

/// One colormap of the gallery, sampled at the requested number of levels.
struct ColormapEntry {
    /// `"signed"` or `"magnitude"`; the family of both is `"roles"`.
    name: &'static str,
    /// Colors from the low to the high end.
    colors: Vec<[u8; 3]>,
}

/// One tile of a gallery figure: its title and its named rows of colors.
struct Tile<'a> {
    /// Tile title, drawn in a monospace font.
    title: &'a str,
    /// Row names and colors, the first row at the top.
    rows: Vec<(&'a str, &'a [[u8; 3]])>,
}

/// Read the command words `arguments` (the process arguments without the program name).
///
/// The run options `--no-show`, `--no-save`, and `--output DIRECTORY` go to the returned [`RunOptions`].
/// `--number-levels N` takes an integer of at least 2. `--help` prints the options and returns `None`.
/// The check runs here, so invalid input creates no run folder.
/// Output: the run options, which have not created a folder yet, and the level count.
/// Errors: an input error for an unknown option, a missing value, or a value outside its domain.
fn parse_arguments(
    arguments: impl IntoIterator<Item = OsString>,
) -> Result<Option<(RunOptions, usize)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut number_levels = 64;
    let mut inputs = arguments.into_iter();
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        match flag.as_str() {
            "--help" | "-h" => {
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Show every color palette and both role colormaps.\n\n\
                     --number-levels N   Levels of each colormap, at least 2 (default 64)\n\
                     --no-show           Save the run folder, but do not open the figure index\n\
                     --no-save           Write no file\n\
                     --output DIRECTORY  Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--number-levels" => {
                let text = inputs
                    .next()
                    .map(|value| value.to_string_lossy().into_owned())
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput(format!("{flag} requires a value"))
                    })?;
                number_levels = text.parse().map_err(|_| {
                    DesignOptError::InvalidInput(format!("{flag} cannot read the value {text:?}"))
                })?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson option is --number-levels, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    if number_levels < 2 {
        return Err(DesignOptError::InvalidInput(
            "--number-levels must be an integer of at least 2".into(),
        ));
    }
    Ok(Some((run, number_levels)))
}

/// Collect every palette and both role colormaps, print the gallery summary, and draw both figures.
///
/// Reference result: 21 palettes (the 8 color roles, IBM with 5 colors, Okabe-Ito with 8, and the 18 Tol palettes
/// with 7, 5, 7, 10, 8, 6, 6, 9, 12, 18, 10, 10, 10, 24, 12, 15, 24, and 35 colors) and 2 colormaps of `N` rows
/// each. With an odd `N`, the middle row of `signed` is the grey `SIGNED_ZERO_COLOR`. The run returns an error
/// when one of these checks fails.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, number_levels)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let out = run.start()?;
    let mut roles = vec![GOOD_COLOR, BAD_COLOR];
    roles.extend(ITEM_COLORS);
    roles.extend([NEUTRAL_COLOR, PHASE_COLOR]);
    let mut palettes = vec![
        PaletteEntry {
            family: "roles",
            name: "color roles".into(),
            colors: roles,
        },
        PaletteEntry {
            family: "ibm",
            name: "IBM".into(),
            colors: color_palette_ibm(None)?,
        },
        PaletteEntry {
            family: "okabe-ito",
            name: "Okabe-Ito".into(),
            colors: color_palette_okabe_ito(None)?,
        },
    ];
    for palette in TolPalette::ALL {
        palettes.push(PaletteEntry {
            family: "tol",
            name: palette.as_str().into(),
            colors: color_palette_tol(None, palette)?,
        });
    }
    say!(out, "{} palettes:", palettes.len());
    for palette in &palettes {
        say!(
            out,
            "  {:>9}  {:<20} {:3} colors",
            palette.family,
            palette.name,
            palette.colors.len()
        );
    }
    // Fractions k / (N - 1) from 0 to 1; with an odd N, the middle fraction is exactly 0.5.
    let fractions: Vec<f64> = (0..number_levels)
        .map(|k| k as f64 / (number_levels - 1) as f64)
        .collect();
    let colormaps = [
        ColormapEntry {
            name: "signed",
            colors: fractions.iter().map(|f| diverging_color(*f)).collect(),
        },
        ColormapEntry {
            name: "magnitude",
            colors: fractions.iter().map(|f| sequential_color(*f)).collect(),
        },
    ];
    say!(
        out,
        "{} colormaps at {number_levels} levels: 2 role maps (signed, magnitude). The viridis-family and cmocean maps are in DesignOptPy only.",
        colormaps.len()
    );
    for line in [
        "Use a palette for categories, such as the lines of several methods, and a colormap for ordered values, such as contours and surfaces.",
        "Figure roles: green only for good designs and red only for bad designs; item colors for series; grey for references and phases.",
        "A signed quantity takes the signed map with limits symmetric about zero; a quantity of one sign takes the magnitude map.",
        "IBM, Okabe-Ito, and Tol palettes are designed for color-vision deficiency; viridis is perceptually uniform, also in grayscale.",
        "Sequential maps change in one direction; diverging maps (such as balance) have a neutral center; cyclic maps (such as phase) have equal ends.",
        "Some Tol palettes use their last color for missing data. The gallery does not simulate color-vision deficiency.",
    ] {
        say!(out, "{line}");
    }

    // Self-check of the catalogue counts and the role maps.
    let tol_counts: Vec<usize> = palettes
        .iter()
        .filter(|palette| palette.family == "tol")
        .map(|palette| palette.colors.len())
        .collect();
    let middle_is_zero_color =
        number_levels % 2 == 0 || colormaps[0].colors[(number_levels - 1) / 2] == SIGNED_ZERO_COLOR;
    if palettes.len() != 21
        || tol_counts != TOL_COLOR_COUNTS
        || colormaps
            .iter()
            .any(|colormap| colormap.colors.len() != number_levels)
        || !middle_is_zero_color
    {
        return Err(DesignOptError::Numerical(
            "the gallery must hold 21 palettes with the stored Tol counts and two colormaps of the requested levels, with a grey middle row of the signed map".into(),
        ));
    }

    if out.folder().is_some() {
        let columns = palettes
            .iter()
            .map(|palette| palette.colors.len())
            .max()
            .unwrap_or(1);
        let rows = |family_is_tol: bool| -> Vec<(&str, &[[u8; 3]])> {
            palettes
                .iter()
                .filter(|palette| (palette.family == "tol") == family_is_tol)
                .map(|palette| (palette.name.as_str(), palette.colors.as_slice()))
                .collect()
        };
        let palette_tiles = [
            Tile {
                title: "color roles, color_palette_ibm(None), color_palette_okabe_ito(None)",
                rows: rows(false),
            },
            Tile {
                title: "color_palette_tol(None, palette)",
                rows: rows(true),
            },
        ];
        out.write_svg(
            "palettes.svg",
            &gallery_svg(&palette_tiles, Layout::Swatches { columns }, 640),
        )?;
        let colormap_tiles = [Tile {
            title: "diverging_color, sequential_color",
            rows: colormaps
                .iter()
                .map(|colormap| (colormap.name, colormap.colors.as_slice()))
                .collect(),
        }];
        out.write_svg(
            "colormaps.svg",
            &gallery_svg(&colormap_tiles, Layout::Bars, 300),
        )?;
    }
    out.finish()
}

/// How a gallery row places its colors.
#[derive(Clone, Copy)]
enum Layout {
    /// Color `k` fills `[k + 0.05, k + 0.95]` of `columns` equal columns, with a thin grey edge.
    Swatches {
        /// Column count of the longest row; every tile uses it, so equal positions line up.
        columns: usize,
    },
    /// The `n` colors of a row fill `n` equal rectangles from 0 to 1, without edges.
    Bars,
}

/// Escape text for an SVG element or attribute with the five XML entities.
fn escape_xml(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Write a gallery figure of stacked tiles, 900 pixels wide and `height` pixels high, on a white background.
///
/// Inputs: the tiles (each with a title and named rows of colors), the row layout, and the figure height. The
/// figure height is split between the tiles in proportion to their row count plus one; the extra row holds the
/// tile title. Each row is 0.8 row heights high, with its name at the left in `FONT_FAMILY` (11 pixels); the tile
/// title is drawn in a generic monospace font (12 pixels), because it names code. Text takes `NEUTRAL_COLOR`.
/// Output: the SVG document with `plotted` equal to the number of drawn rectangles and `skipped` equal to 0.
fn gallery_svg(tiles: &[Tile<'_>], layout: Layout, height: u32) -> SvgPlot {
    let (width, left, right, margin) = (900.0, 150.0, 20.0, 10.0);
    let units: usize = tiles.iter().map(|tile| tile.rows.len() + 1).sum();
    let unit = (f64::from(height) - 2.0 * margin) / units as f64;
    let plot_width = width - left - right;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\">\
         <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>"
    );
    let hex = |color: [u8; 3]| format!("#{:02x}{:02x}{:02x}", color[0], color[1], color[2]);
    let text_color = hex(NEUTRAL_COLOR);
    let mut plotted = 0;
    let mut top = margin;
    for tile in tiles {
        // The writes below go to a String, which cannot fail.
        let _ = write!(
            svg,
            "<text x=\"{:.2}\" y=\"{:.2}\" font-family=\"monospace\" font-size=\"12\" text-anchor=\"middle\" fill=\"{text_color}\">{}</text>",
            left + plot_width / 2.0,
            top + 0.65 * unit,
            escape_xml(tile.title)
        );
        for (row, (name, colors)) in tile.rows.iter().enumerate() {
            let center = top + unit * (row as f64 + 1.5);
            let (low, high) = (center - 0.4 * unit, center + 0.4 * unit);
            let _ = write!(
                svg,
                "<text x=\"{:.2}\" y=\"{:.2}\" font-family=\"{}\" font-size=\"11\" text-anchor=\"end\" dominant-baseline=\"middle\" fill=\"{text_color}\">{}</text>",
                left - 8.0,
                center,
                escape_xml(FONT_FAMILY),
                escape_xml(name)
            );
            for (k, color) in colors.iter().enumerate() {
                let (x0, x1, edge) = match layout {
                    Layout::Swatches { columns } => {
                        let column = plot_width / columns as f64;
                        (
                            left + (k as f64 + 0.05) * column,
                            left + (k as f64 + 0.95) * column,
                            format!(" stroke=\"{}\" stroke-width=\"0.5\"", hex(EDGE_COLOR)),
                        )
                    }
                    Layout::Bars => {
                        let step = plot_width / colors.len() as f64;
                        (
                            left + k as f64 * step,
                            left + (k + 1) as f64 * step,
                            " shape-rendering=\"crispEdges\"".to_owned(),
                        )
                    }
                };
                let _ = write!(
                    svg,
                    "<rect x=\"{x0:.3}\" y=\"{low:.3}\" width=\"{:.3}\" height=\"{:.3}\" fill=\"{}\"{edge}/>",
                    x1 - x0,
                    high - low,
                    hex(*color)
                );
                plotted += 1;
            }
        }
        top += unit * (tile.rows.len() + 1) as f64;
    }
    svg.push_str("</svg>");
    SvgPlot {
        svg,
        plotted,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
