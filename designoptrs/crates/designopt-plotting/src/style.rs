// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared look of the native SVG figures: font, colors with fixed meanings, and color maps.
//!
//! Every figure has a white background and dark text. The colors start from Paul Tol's "bright"
//! palette, which stays distinguishable for the common forms of color-vision deficiency (CVD).
//! Two colors keep one meaning in every figure: green ([`GOOD_COLOR`]) marks good, accepted,
//! or feasible designs, and red ([`BAD_COLOR`]) marks bad, rejected, or infeasible ones.
//! Series that only need to be told apart take [`ITEM_COLORS`], so they never read as good or
//! bad. Grey ([`NEUTRAL_COLOR`] and [`PHASE_COLOR`]) is for references, shading, and annotations.
//!
//! The palette is checked with a CVD simulation. The simulation of Machado, Oliveira, and
//! Fernandes (2009) maps a color, as linear sRGB, to the color that a viewer with protanopia,
//! deuteranopia, or tritanopia sees. The CIEDE2000 color difference (dE00) then measures how far
//! apart two simulated colors look; about 1 is the smallest difference that the eye notices. A
//! role color is useful only if it stays apart from every other role color under all four visions
//! (normal and the three simulations). The item colors after Tol's four were chosen by a search
//! for the largest worst-case dE00 over these visions, with green and red hues and greys left out
//! because they carry other roles.

/// Font stack of all text: CMU Serif, the Computer Modern of LaTeX documents, which the crate
/// bundles (see the `fonts` module of the crate).
///
/// Layout measures text in CMU Serif. A viewer without it takes Latin Modern Roman, which has the
/// same widths, or one of the Times-like faces, which are narrower, so text keeps inside its
/// room. They come before the generic `serif`, which is often the wider DejaVu Serif on Linux.
/// The second name, DesignOpt Nabla, is the one-glyph face of the nabla "∇", which CMU Serif
/// lacks; an SVG with the embedded font carries it.
pub const FONT_FAMILY: &str = "'CMU Serif', 'DesignOpt Nabla', 'Latin Modern Roman', \
     'Computer Modern', 'Liberation Serif', 'Nimbus Roman', 'TeX Gyre Termes', 'Times New Roman', \
     serif";

/// Pixels per printed inch of every figure: 640 pixels print 6.4 inches wide.
///
/// The pixel is the SVG user unit. Every size of this module that is given in points converts at
/// [`PIXELS_PER_POINT`]. The PNG copies of the examples take 2 raster pixels per pixel, so they
/// have 200 raster pixels per printed inch, as the DesignOptPy images.
pub const PIXELS_PER_INCH: f64 = 100.0;

/// Pixels per typographic point (1/72 inch): 100/72 = 1.389.
pub const PIXELS_PER_POINT: f64 = PIXELS_PER_INCH / 72.0;

/// Base text size in points of a full-width figure: tick labels, general text, legend entries,
/// and notes.
///
/// Ten points is the body text size of most papers, so figure text reads as part of the page.
/// [`FigureColumn::scale`] scales it for a single-column figure.
pub const FONT_SIZE: f64 = 10.0;

/// Size of axis labels, color-key titles, and panel titles, in multiples of [`FONT_SIZE`]: 11 points
/// at the full width. A panel title equals the axis labels, so it is never the weakest text of its
/// panel.
pub const LABEL_SIZE_FACTOR: f64 = 1.1;

/// Size of figure and grid titles, in multiples of [`FONT_SIZE`]: 12 points at the full width.
pub const TITLE_SIZE_FACTOR: f64 = 1.2;

/// Smallest text size in points of any figure: 8, the base size of the single-column figure.
///
/// A view that shrinks text to make it fit, such as a long title in a narrow panel, stops at this
/// size. Most journals ask for at least 8 points at the printed size.
pub const MINIMUM_TEXT_SIZE: f64 = 8.0;

/// Width in points of a data line (curves, paths, box edges) in a full-width figure.
pub const LINE_WIDTH: f64 = 1.5;

/// Diameter in points of a data marker in a full-width figure: three data line widths.
///
/// A marker of three line widths stays visible on its line and does not hide its neighbors. A
/// view with many markers draws them smaller (see the marker rule of each view).
pub const MARKER_SIZE: f64 = 4.5;

/// Width in points of the axis lines (spines) and the tick marks, at every print width.
pub const SPINE_WIDTH: f64 = 0.8;

/// Width in points of the grid lines, at every print width.
pub const GRID_WIDTH: f64 = 0.5;

/// [`SPINE_WIDTH`] in pixels (1.11), the stroke width of axis lines and tick marks.
pub(crate) const SPINE_PIXELS: f64 = SPINE_WIDTH * PIXELS_PER_POINT;
/// [`GRID_WIDTH`] in pixels (0.69), the stroke width of grid lines.
pub(crate) const GRID_PIXELS: f64 = GRID_WIDTH * PIXELS_PER_POINT;

/// Length of a line or patch symbol of a legend entry, in multiples of the legend text size (em).
pub const LEGEND_HANDLE_LENGTH: f64 = 1.6;
/// Gap between a legend symbol and its text, in em.
pub const LEGEND_HANDLE_GAP: f64 = 0.5;
/// Gap between two legend entries of one row, in em.
pub const LEGEND_COLUMN_GAP: f64 = 1.2;
/// Gap between two legend rows, in em: a row is 1.3 legend sizes high.
pub const LEGEND_ROW_GAP: f64 = 0.3;
/// Distance between the lines of one wrapped legend entry, in em. It is smaller than a row
/// (1 + [`LEGEND_ROW_GAP`]), so a wrapped line stays closer to its own entry than to the next one.
pub const LEGEND_LINE_STEP: f64 = 1.0;

/// Paul Tol "bright" blue.
pub const BLUE: [u8; 3] = [0x44, 0x77, 0xAA];
/// Paul Tol "bright" cyan, a light color that needs a darker outline on white.
pub const CYAN: [u8; 3] = [0x66, 0xCC, 0xEE];
/// Paul Tol "bright" yellow, a light color that needs a darker outline on white.
pub const YELLOW: [u8; 3] = [0xCC, 0xBB, 0x44];
/// Paul Tol "bright" purple.
pub const PURPLE: [u8; 3] = [0xAA, 0x33, 0x77];
/// Periwinkle (#8888EE), the fifth item color.
pub const PERIWINKLE: [u8; 3] = [0x88, 0x88, 0xEE];
/// Dark brown (#664400), the sixth item color.
pub const DARK_BROWN: [u8; 3] = [0x66, 0x44, 0x00];
/// Ultramarine (#1100EE), the seventh item color.
pub const ULTRAMARINE: [u8; 3] = [0x11, 0x00, 0xEE];
/// Mauve (#BB88AA), the eighth item color.
pub const MAUVE: [u8; 3] = [0xBB, 0x88, 0xAA];

/// Color of good, accepted, or feasible designs, and only of those (Paul Tol "bright" green).
pub const GOOD_COLOR: [u8; 3] = [0x22, 0x88, 0x33];
/// Color of bad, rejected, or infeasible designs, and only of those (Paul Tol "bright" red).
/// Markers in this color are drawn as crosses, so the category also survives grayscale printing.
pub const BAD_COLOR: [u8; 3] = [0xEE, 0x66, 0x77];
/// Dark red of the open rings that mark physically infeasible designs (#77333C).
///
/// It is [`BAD_COLOR`] with each channel halved, so the rings keep the "rejected" meaning of red
/// but are much darker (CIELAB lightness L* 31) than the red crosses of bad designs (L* 61). The
/// two stay at least CIEDE2000 24 apart under every simulated color-vision deficiency, where both
/// reds would otherwise become the same grey.
pub const INFEASIBLE_RING_COLOR: [u8; 3] = [0x77, 0x33, 0x3C];
/// Eight colors that tell series apart without a good or bad meaning.
///
/// The first four are Paul Tol's blue, cyan, yellow, and purple. Periwinkle, dark brown,
/// ultramarine, and mauve follow. They come from a search over the sRGB colors with 16 levels per
/// channel, with CIELAB lightness 30 to 82, no green or red hue, and no grey. The search maximized
/// the worst-case CIEDE2000 difference (dE00) under normal vision and simulated protanopia,
/// deuteranopia, and tritanopia, against the other item colors, [`GOOD_COLOR`], [`BAD_COLOR`],
/// [`NEUTRAL_COLOR`], and [`PHASE_COLOR`]. The first six colors stay at least dE00 12.8 apart from
/// each other and from those role colors, with one exception that Tol's palette already has: blue
/// and green are dE00 8.6 apart under tritanopia. The seventh and eighth colors bring the worst case
/// down to 11.7 (mauve and light grey under deuteranopia), so views that draw many item lines give
/// them another line style ([`ITEMS_PER_LINE_STYLE`]).
pub const ITEM_COLORS: [[u8; 3]; 8] = [
    BLUE,
    CYAN,
    YELLOW,
    PURPLE,
    PERIWINKLE,
    DARK_BROWN,
    ULTRAMARINE,
    MAUVE,
];
/// Number of consecutive items that share one dash pattern in a view that draws many item lines.
///
/// The first six [`ITEM_COLORS`] stay apart by color alone. The seventh and eighth are closer to
/// other role colors, so a view that numbers its lines (for example, a design-variable history)
/// draws items 1 to 6 solid, items 7 to 12 dashed, and so on. The first 24 items then differ in
/// color or dash pattern.
pub const ITEMS_PER_LINE_STYLE: usize = 6;
/// Dark grey for reference lines, annotations, and neutral keys.
pub const NEUTRAL_COLOR: [u8; 3] = [0x44, 0x44, 0x44];
/// Light grey for shaded regions and undeformed reference geometry.
pub const PHASE_COLOR: [u8; 3] = [0xBB, 0xBB, 0xBB];

/// Boundary line of the consolidation shading and edge of light grey bars (#8C8C8C).
pub(crate) const PHASE_EDGE_COLOR: [u8; 3] = [0x8C, 0x8C, 0x8C];
/// Fill of recorded time that no stage timer covers, drawn with a dense hatch (#EEEEEE).
pub(crate) const UNATTRIBUTED_COLOR: [u8; 3] = [0xEE, 0xEE, 0xEE];
/// Band of the minimum-to-maximum range of the other method's runs (#BDBDBD).
pub(crate) const OTHER_METHOD_BAND: [u8; 3] = [0xBD, 0xBD, 0xBD];
/// Edge of the other-method band (#A6A6A6).
pub(crate) const OTHER_METHOD_EDGE: [u8; 3] = [0xA6, 0xA6, 0xA6];
/// Thin reference line of a ratio of one (#777777).
pub(crate) const RATIO_REFERENCE_COLOR: [u8; 3] = [0x77, 0x77, 0x77];
/// The other runs, drawn faintly behind the run of a detail panel (#E2E2E2).
pub(crate) const CONTEXT_RUN_COLOR: [u8; 3] = [0xE2, 0xE2, 0xE2];
/// Guide lines and detail-window frames (#888888).
pub(crate) const GUIDE_COLOR: [u8; 3] = [0x88, 0x88, 0x88];
/// Edge of the open training-design circles and color of the training-design points of the
/// learning-progress figures (#5A5A5A).
pub(crate) const TRAINING_EDGE_COLOR: [u8; 3] = [0x5A, 0x5A, 0x5A];
/// Ring of the support vectors of a classifier training figure with more than 40 samples (#666666),
/// lighter than [`NEUTRAL_COLOR`], so dense rings stay quieter than the class markers.
pub(crate) const DENSE_SUPPORT_RING_COLOR: [u8; 3] = [0x66, 0x66, 0x66];

/// Width class of a figure: the full text width of a page, or one column of a two-column paper.
///
/// [`figure_size`], [`crate::FigureOptions::with_shape`], and the SSO run-history views
/// ([`crate::sso_metric_views`], [`crate::sso_comparison_views`]) take it. `Full` draws 640
/// pixels (6.4 inches) wide and `Single` 340 pixels (3.4 inches) wide, at [`PIXELS_PER_INCH`].
///
/// A 6.4-inch figure scaled to a 3.4-inch column would shrink 10-point text to about 5.3 points,
/// below the size of the paper text. The single-column figure is drawn at 3.4 inches instead, with
/// text, data lines, and markers at [`FigureColumn::scale`] (0.8) of their full size. Its smallest
/// text is then [`MINIMUM_TEXT_SIZE`], and it prints at that size without scaling. Spines and grid
/// lines are already near the thinnest lines that print reliably, so they do not scale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FigureColumn {
    /// The full text width (640 pixels).
    #[default]
    Full,
    /// One column of a two-column paper (340 pixels).
    Single,
}

impl FigureColumn {
    /// Return the interface name: `"full"` or `"single"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Single => "single",
        }
    }

    /// Return the width class that `name` selects under the choice-name rule of
    /// [`designopt_core::choice_names`], or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["full", "single"]) {
            Some("full") => Some(Self::Full),
            Some("single") => Some(Self::Single),
            _ => None,
        }
    }

    /// Return the figure width in pixels: 640 for `Full`, 340 for `Single`.
    pub const fn width(self) -> u32 {
        match self {
            Self::Full => 640,
            Self::Single => 340,
        }
    }

    /// Return the factor on the text sizes, data line widths, and marker sizes of the full-width
    /// figure: 1 for `Full`, 0.8 for `Single`.
    pub const fn scale(self) -> f64 {
        match self {
            Self::Full => 1.0,
            Self::Single => 0.8,
        }
    }

    /// Return the factor that scales the full-width heights: 1 for `Full`, 340/640 for `Single`.
    pub fn height_scale(self) -> f64 {
        f64::from(self.width()) / 640.0
    }
}

/// The golden ratio, (1 + √5) / 2 = 1.6180339887...
///
/// The side ratio of [`FigureShape::GoldenLandscape`] and [`FigureShape::GoldenPortrait`]: the
/// proportion whose long side relates to the short side as the sum of both sides to the long side.
pub const GOLDEN_RATIO: f64 = std::f64::consts::GOLDEN_RATIO;

/// The ISO 216 paper ratio, √2 = 1.4142135623...
///
/// The side ratio of [`FigureShape::IsoLandscape`] and [`FigureShape::IsoPortrait`], and of the
/// A-series paper sizes. Two such rectangles joined at their long sides make one rectangle of the
/// same ratio, so a 2 by 2 grid of ISO panels is an ISO figure again.
pub const ISO_RATIO: f64 = std::f64::consts::SQRT_2;

/// Side of the full-width square figure in pixels: 4.8 inches at 100 pixels per inch.
const SQUARE_SIDE: u32 = 480;

/// Largest height of a portrait figure in pixels: 8.5 inches at 100 pixels per inch, so a figure
/// and its caption fit on a page.
const PORTRAIT_HEIGHT_CAP: u32 = 850;

/// Shape of a figure: one of four side ratios (2:1, golden, ISO 216, and 1:1), in landscape or in
/// portrait.
///
/// [`figure_size`] turns a shape and a [`FigureColumn`] into a size in pixels. The figure kinds of
/// each ratio:
///
/// - Golden ([`GOLDEN_RATIO`], default): figures with a long horizontal coordinate. SSO metric
///   views, single batch histories, convergence and history plots, bar charts, fits, and cost
///   figures.
/// - ISO ([`ISO_RATIO`]): a 2 by 2 or 4 by 3 grid of panels, and a square view with a key beside it.
/// - Double (2:1): two square panels side by side, and low, wide content such as one row of value
///   strips. For a row of panels, 2:1 is the widest advised shape: a wider figure prints its
///   panels too small, so a longer row of panels wraps into a grid.
/// - Square: every 3D view, two-coordinate views with one screen scale on both axes, surrogate
///   prediction-against-truth plots, and learning-progress maps. A 3D view or an equal-scale view
///   fills a square region, so a wider frame leaves empty sides.
///
/// A figure whose natural height follows its content (a height per panel row) takes the shape
/// nearest to that height ([`nearest_shape_height`]), and its rows fill the shape.
///
/// The views choose these shapes as defaults; they are not the only allowed sizes. Any other size
/// is fine when the caller asks for it, or when the content needs it, such as a drawing to scale
/// of a long, flat truss (4:1).
///
/// The size is the size of the saved image: the title, the legend, and the notes take their room
/// inside it, and the data area gets the rest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FigureShape {
    /// Width / height is 2: 640 x 320 pixels at full width.
    DoubleLandscape,
    /// Width / height is the golden ratio: 640 x 396 pixels at full width.
    #[default]
    GoldenLandscape,
    /// Width / height is √2: 640 x 453 pixels at full width.
    IsoLandscape,
    /// Width equals height: 480 x 480 pixels at full width.
    Square,
    /// Height / width is √2, the height at most 850 pixels: 601 x 850 at full width.
    IsoPortrait,
    /// Height / width is the golden ratio, the height at most 850 pixels: 525 x 850 at full width.
    GoldenPortrait,
    /// Height / width is 2, the height at most 850 pixels: 425 x 850 at full width.
    DoublePortrait,
}

impl FigureShape {
    /// Every shape, from the widest to the tallest.
    pub const ALL: [Self; 7] = [
        Self::DoubleLandscape,
        Self::GoldenLandscape,
        Self::IsoLandscape,
        Self::Square,
        Self::IsoPortrait,
        Self::GoldenPortrait,
        Self::DoublePortrait,
    ];

    /// Return the interface name, such as `"golden_landscape"` or `"square"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DoubleLandscape => "double_landscape",
            Self::GoldenLandscape => "golden_landscape",
            Self::IsoLandscape => "iso_landscape",
            Self::Square => "square",
            Self::IsoPortrait => "iso_portrait",
            Self::GoldenPortrait => "golden_portrait",
            Self::DoublePortrait => "double_portrait",
        }
    }

    /// Return the shape that `name` selects under the choice-name rule of
    /// [`designopt_core::choice_names`], or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        let selected = designopt_core::choice!(
            name,
            [
                "double_landscape",
                "golden_landscape",
                "iso_landscape",
                "square",
                "iso_portrait",
                "golden_portrait",
                "double_portrait"
            ]
        )?;
        Self::ALL
            .into_iter()
            .find(|shape| shape.as_str() == selected)
    }

    /// Return width / height: 2, φ, √2, 1, 1/√2, 1/φ, or 1/2.
    pub fn ratio(self) -> f64 {
        match self {
            Self::DoubleLandscape => 2.0,
            Self::GoldenLandscape => GOLDEN_RATIO,
            Self::IsoLandscape => ISO_RATIO,
            Self::Square => 1.0,
            Self::IsoPortrait => 1.0 / ISO_RATIO,
            Self::GoldenPortrait => 1.0 / GOLDEN_RATIO,
            Self::DoublePortrait => 0.5,
        }
    }
}

/// Return the size `[width, height]` in pixels of a figure of `shape` in the width class `column`.
///
/// Inputs: a shape and a width class. Output: two whole pixel counts, rounded to the nearest
/// pixel, each at least the 240 by 200 pixel minimum of [`crate::FigureOptions::validate`]:
///
/// | Shape | `Full` | `Single` | Rule |
/// | --- | --- | --- | --- |
/// | `DoubleLandscape` | 640 x 320 | 340 x 210 | column width `w`, height `w / 2`; golden at `Single` |
/// | `GoldenLandscape` | 640 x 396 | 340 x 210 | column width `w`, height `w / φ` |
/// | `IsoLandscape` | 640 x 453 | 340 x 240 | column width `w`, height `w / √2` |
/// | `Square` | 480 x 480 | 340 x 340 | side `min(480, w)` |
/// | `IsoPortrait` | 601 x 850 | 340 x 481 | width `w`, height `w √2`; above 850, height 850 |
/// | `GoldenPortrait` | 525 x 850 | 340 x 550 | width `w`, height `w φ`; above 850, height 850 |
/// | `DoublePortrait` | 425 x 850 | 340 x 680 | width `w`, height `2 w`; above 850, height 850 |
///
/// `φ` is the [`GOLDEN_RATIO`]. A capped portrait shape keeps its ratio: its width is 850 times
/// the ratio. At `Single`, `DoubleLandscape` takes the `GoldenLandscape` size: a 170-pixel height
/// leaves too little room for data below a title and a legend. [`crate::FigureOptions::default`]
/// takes the full-width golden landscape size.
///
/// A 3D view keeps a fixed box aspect and an equal-scale view a fixed data aspect; in a landscape
/// frame both leave empty sides, so a square frame shows them larger. The portrait cap keeps a tall
/// figure on one page.
pub fn figure_size(shape: FigureShape, column: FigureColumn) -> [u32; 2] {
    let width = column.width();
    let shape = match (shape, column) {
        (FigureShape::DoubleLandscape, FigureColumn::Single) => FigureShape::GoldenLandscape,
        _ => shape,
    };
    let ratio = shape.ratio();
    if shape == FigureShape::Square {
        let side = width.min(SQUARE_SIDE);
        return [side, side];
    }
    if ratio > 1.0 {
        return [width, (f64::from(width) / ratio).round() as u32];
    }
    let height = (f64::from(width) / ratio).round() as u32;
    if height <= PORTRAIT_HEIGHT_CAP {
        [width, height]
    } else {
        [
            (f64::from(PORTRAIT_HEIGHT_CAP) * ratio).round() as u32,
            PORTRAIT_HEIGHT_CAP,
        ]
    }
}

/// Narrowest column in pixels of a multi-panel view whose `figure.width` is the width of the
/// whole view: a panel with its legend and axis labels needs it at the text sizes of the full
/// width class.
pub(crate) const MIN_COLUMN_WIDTH: u32 = 300;

/// Return the column count of a view `width` pixels wide that has up to `columns` panel columns:
/// the most columns of at least [`MIN_COLUMN_WIDTH`] pixels, at least one. A narrow view thus
/// stacks its panels in one column instead of shrinking them below a legible size.
pub(crate) fn fitted_columns(width: u32, columns: usize) -> usize {
    ((width / MIN_COLUMN_WIDTH) as usize).clamp(1, columns.max(1))
}

/// Return the height in pixels of the shape at `width` whose side ratio is nearest to
/// `width / natural_height`.
///
/// A figure whose natural height follows its content (a height per panel row, per bar, or per
/// legend line) takes this height instead, and its rows fill it. The nearest ratio is the nearest
/// on a logarithmic scale, so 10 % too wide and 10 % too high count the same. The width stays, so
/// the text keeps its size relative to the figure. A figure is at most √2 times as high as wide,
/// so the tallest shape is [`FigureShape::IsoPortrait`]: a taller natural height makes the rows
/// smaller. Inputs: `width` positive; `natural_height` positive and finite. Output:
/// `width / ratio`, rounded to the nearest pixel.
pub fn nearest_shape_height(width: u32, natural_height: f64) -> u32 {
    let natural = (f64::from(width) / natural_height).ln();
    let ratio = FigureShape::ALL
        .into_iter()
        .map(FigureShape::ratio)
        .filter(|&ratio| ratio >= std::f64::consts::FRAC_1_SQRT_2 - 1e-12)
        .min_by(|a, b| {
            (a.ln() - natural)
                .abs()
                .total_cmp(&(b.ln() - natural).abs())
        })
        .unwrap_or(GOLDEN_RATIO);
    (f64::from(width) / ratio).round() as u32
}

/// Marker glyph of a data series, named after its shape.
///
/// Every filled glyph of one radius encloses the area of the circle of that radius, so no shape
/// looks heavier than another; [`MarkerShape::Dot`] is smaller on purpose. The table gives the
/// matching Matplotlib marker code of each name.
///
/// | Variant | Name | Matplotlib code | Drawn as |
/// | --- | --- | --- | --- |
/// | `Dot` | `dot` | `.` | small filled circle |
/// | `Circle` | `circle` | `o` | circle |
/// | `Square` | `square` | `s` | square |
/// | `Diamond` | `diamond` | `D` | diamond |
/// | `ThinDiamond` | `thin-diamond` | `d` | narrow diamond |
/// | `TriangleUp` | `triangle-up` | `^` | triangle, apex up |
/// | `TriangleDown` | `triangle-down` | `v` | triangle, apex down |
/// | `TriangleLeft` | `triangle-left` | `<` | triangle, apex left |
/// | `TriangleRight` | `triangle-right` | `>` | triangle, apex right |
/// | `Pentagon` | `pentagon` | `p` | regular pentagon |
/// | `Hexagon` | `hexagon` | `h` | regular hexagon |
/// | `Plus` | `plus` | `+` | two strokes |
/// | `Cross` | `cross` | `x` | two diagonal strokes |
/// | `FilledPlus` | `filled-plus` | `P` | filled plus shape |
/// | `FilledCross` | `filled-cross` | `X` | filled x shape |
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerShape {
    /// Small filled circle.
    Dot,
    /// Circle.
    Circle,
    /// Square.
    Square,
    /// Diamond (a square on its corner).
    Diamond,
    /// Narrow diamond.
    ThinDiamond,
    /// Triangle with its apex up.
    TriangleUp,
    /// Triangle with its apex down.
    TriangleDown,
    /// Triangle with its apex left.
    TriangleLeft,
    /// Triangle with its apex right.
    TriangleRight,
    /// Regular pentagon.
    Pentagon,
    /// Regular hexagon.
    Hexagon,
    /// Plus sign of two strokes.
    Plus,
    /// Diagonal cross of two strokes.
    Cross,
    /// Filled plus shape.
    FilledPlus,
    /// Filled diagonal cross shape.
    FilledCross,
}

impl MarkerShape {
    /// Every shape, in the order of the table above.
    pub const ALL: [Self; 15] = [
        Self::Dot,
        Self::Circle,
        Self::Square,
        Self::Diamond,
        Self::ThinDiamond,
        Self::TriangleUp,
        Self::TriangleDown,
        Self::TriangleLeft,
        Self::TriangleRight,
        Self::Pentagon,
        Self::Hexagon,
        Self::Plus,
        Self::Cross,
        Self::FilledPlus,
        Self::FilledCross,
    ];

    /// Return the interface name, such as `"triangle-up"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dot => "dot",
            Self::Circle => "circle",
            Self::Square => "square",
            Self::Diamond => "diamond",
            Self::ThinDiamond => "thin-diamond",
            Self::TriangleUp => "triangle-up",
            Self::TriangleDown => "triangle-down",
            Self::TriangleLeft => "triangle-left",
            Self::TriangleRight => "triangle-right",
            Self::Pentagon => "pentagon",
            Self::Hexagon => "hexagon",
            Self::Plus => "plus",
            Self::Cross => "cross",
            Self::FilledPlus => "filled-plus",
            Self::FilledCross => "filled-cross",
        }
    }

    /// Return the shape that `name` selects under the choice-name rule of
    /// [`designopt_core::choice_names`], or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|shape| designopt_core::choice_names::choice_name_matches(name, shape.as_str()))
    }

    /// Return whether the glyph is drawn as strokes only (plus and cross), so it has no fill.
    pub const fn is_stroke(self) -> bool {
        matches!(self, Self::Plus | Self::Cross)
    }
}
designopt_core::assert_choice_names!(MarkerShape);

/// Low end of the light objective field behind design paths: white. The field runs from this
/// color to [`FIELD_HIGH`].
pub(crate) const FIELD_LOW: [u8; 3] = [0xFF, 0xFF, 0xFF];
/// High end of the light objective field: slate grey (#97A8BA, CIELAB lightness L* 68). Ten bands
/// then differ by about 2.3 CIEDE2000 units each, about two just-noticeable differences. The field
/// stays lighter than the item colors and the red hatch of infeasible regions, so marks on top of
/// it stay readable.
pub(crate) const FIELD_HIGH: [u8; 3] = [0x97, 0xA8, 0xBA];
/// Thin outline of the design bounds inside a padded design panel, and of the field color key.
pub(crate) const BOUNDS_OUTLINE_COLOR: [u8; 3] = [0x9A, 0x9A, 0x9A];
/// Low end of the objective surface of a result dashboard.
pub(crate) const SURFACE_LOW: [u8; 3] = [0xE8, 0xED, 0xF2];
/// High end of the objective surface of a result dashboard.
pub(crate) const SURFACE_HIGH: [u8; 3] = [0x3F, 0x53, 0x68];
/// Open ring of a final population member that is not in the Pareto archive.
pub(crate) const POPULATION_RING_COLOR: [u8; 3] = [0x8C, 0x8C, 0x8C];
/// Dark navy edge of the markers that the order ramp colors by a recorded value: the pairwise
/// projections of the result dashboard and the projections of the scalarized-objective view. One
/// edge for every marker keeps the light ramp end visible on white without changing the perceived
/// order.
pub(crate) const ORDER_EDGE_COLOR: [u8; 3] = [0x1B, 0x33, 0x50];

/// Return the color at `fraction` of the straight sRGB line from `low` to `high`.
///
/// Input: a fraction; values outside `[0, 1]` saturate and NaN gives `low`.
/// Output: the componentwise interpolation, rounded to whole channel values.
pub(crate) fn blend(low: [u8; 3], high: [u8; 3], fraction: f64) -> [u8; 3] {
    let t = if fraction.is_nan() {
        0.0
    } else {
        fraction.clamp(0.0, 1.0)
    };
    std::array::from_fn(|i| (low[i] as f64 + (high[i] as f64 - low[i] as f64) * t).round() as u8)
}

/// Figure background.
pub(crate) const BACKGROUND: &str = "#ffffff";
/// Figure background as color channels, for white marker edges and white text halos.
pub(crate) const BACKGROUND_COLOR: [u8; 3] = [0xFF, 0xFF, 0xFF];
/// Near-black ink of the rings, links, and names that trace one highlighted decision through
/// the panels of a population stage view.
pub(crate) const HIGHLIGHT_COLOR: [u8; 3] = [0x1A, 0x1A, 0x1A];
/// Slate grey of the thin contour lines of an objective background behind design markers
/// (#6F7E8E, L* 52), darker than every band of the field. The point-result dashboards draw their
/// contour lines in it at 0.5 pixels; a caller of [`crate::contour_overlay_svg`] can key its
/// objective contours with it.
pub const FIELD_LINE_COLOR: [u8; 3] = [0x6F, 0x7E, 0x8E];
/// Grey edge of the open circles of population members, also used for the thin outline of the
/// design bounds and the dotted leader of a stack note.
pub(crate) const MEMBER_EDGE_COLOR: [u8; 3] = [0x8C, 0x8C, 0x8C];
/// Main text color: black, as the tick, axis, and legend text of DesignOptPy.
pub(crate) const TEXT: &str = "#000000";
/// Secondary text color, for counts and notes: dark grey `#444444`, as in DesignOptPy.
pub(crate) const MUTED_TEXT: &str = "#444444";
/// Axis lines and tick marks: black, as the spines of DesignOptPy.
pub(crate) const AXIS: &str = "#000000";
/// Box edges of 3D scenes, darker than the grid so they stay visible behind surfaces.
pub(crate) const GRID_DARK: &str = "#c8c8c8";
/// Light grid lines behind the data.
pub(crate) const GRID: &str = "#e4e4e4";

/// Return the item color of the series with a zero-based index.
///
/// An index beyond the eight item colors repeats them; then separate the series with a second cue,
/// such as a marker shape or a dashed line.
pub fn item_color(index: usize) -> [u8; 3] {
    ITEM_COLORS[index % ITEM_COLORS.len()]
}

/// Return a darker shade of a color, for outlines and for text in a series color.
///
/// `factor` in `[0, 1]` scales the red, green, and blue channels; smaller is darker. A factor
/// outside `[0, 1]` is clamped to that interval, and a nonfinite factor keeps the color.
pub fn darker_color(color: [u8; 3], factor: f64) -> [u8; 3] {
    let factor = if factor.is_finite() {
        factor.clamp(0.0, 1.0)
    } else {
        1.0
    };
    color.map(|channel| (channel as f64 * factor).round() as u8)
}

/// Return whether a color is light enough to need a darker outline on white.
///
/// The color is light when its lightness estimate exceeds 0.6, as for the cyan, yellow, and grey
/// of the "bright" palette; blue, red, green, and purple are darker. The estimate weights the
/// encoded channels by the sRGB luminance weights 0.2126, 0.7152, and 0.0722. Without the sRGB
/// linearization, it follows perceived lightness closely enough to sort a palette.
pub fn is_light_color(color: [u8; 3]) -> bool {
    let [red, green, blue] = color.map(|channel| channel as f64 / 255.0);
    0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.6
}

/// Return the color of an ordered quantity on a single-hue blue ramp.
///
/// The ramp runs from light blue at 0 through Paul Tol blue near 0.7 to dark navy at 1. Values
/// outside `[0, 1]` saturate, and NaN gives the light end. Lightness falls monotonically along the
/// ramp, so the order survives grayscale printing and color-vision deficiency. The ramp contains
/// no green or red, which keep their good and bad meanings.
pub fn sequential_color(fraction: f64) -> [u8; 3] {
    ramp(
        fraction,
        0.0,
        &[
            (0.0, [0xDA, 0xE6, 0xF2]),
            (0.4, [0x7E, 0xA6, 0xCF]),
            (0.7, [0x44, 0x77, 0xAA]),
            (1.0, [0x14, 0x26, 0x42]),
        ],
    )
}

/// Mid grey at the center of the diverging map, the color of a zero value (#949494).
///
/// Its contrast ratio with white is 3:1, the smallest contrast that the Web Content Accessibility
/// Guidelines (WCAG 2.1, criterion 1.4.11) ask for graphical objects, so thin marks with a value
/// near zero stay visible.
pub const SIGNED_ZERO_COLOR: [u8; 3] = [0x94, 0x94, 0x94];

/// Return the color of a signed quantity on a blue-grey-ochre diverging map.
///
/// The map runs from dark blue at 0 through the mid grey [`SIGNED_ZERO_COLOR`] at 0.5 (zero for
/// a symmetric range) to dark ochre at 1. Values outside `[0, 1]` saturate, and NaN gives the
/// center.
///
/// Lightness shows the magnitude and hue shows the sign. The CIELAB lightness L* (0 black,
/// 100 white, uniform steps for the eye) falls linearly from 61 at zero to 26 at both ends, so
/// equal magnitudes of opposite sign have the same lightness, also in grayscale print. The hue is
/// full (chroma 36) from one tenth of the range on, so a small value still shows its sign. The
/// map interpolates in sRGB between anchors at most 0.25 apart in relative magnitude, which keeps
/// L* within one unit of the linear target. The ochre arm runs along the blue-yellow axis, which
/// protanopia and deuteranopia keep, and avoids the reserved good (green) and bad (red) colors.
/// The two ends stay at least CIEDE2000 34 apart under every simulated color-vision deficiency.
pub fn diverging_color(fraction: f64) -> [u8; 3] {
    ramp(fraction, 0.5, &DIVERGING_ANCHORS)
}

/// Anchors of the diverging map: (fraction, color). Between anchors the map is linear in sRGB, so
/// a color key that has a stop at every anchor shows exactly the colors of the map.
pub(crate) const DIVERGING_ANCHORS: [(f64, [u8; 3]); 11] = [
    (0.0, [0x03, 0x40, 0x69]),   // L* 26.0, blue
    (0.125, [0x04, 0x55, 0x89]), // L* 34.7
    (0.25, [0x27, 0x6B, 0xA2]),  // L* 43.5
    (0.375, [0x45, 0x81, 0xBA]), // L* 52.3
    (0.45, [0x54, 0x8E, 0xC9]),  // L* 57.5
    (0.5, SIGNED_ZERO_COLOR),    // L* 61.3, grey
    (0.55, [0xA0, 0x88, 0x4A]),  // L* 57.5, ochre
    (0.625, [0x91, 0x7A, 0x3E]), // L* 52.2
    (0.75, [0x7A, 0x65, 0x29]),  // L* 43.5
    (0.875, [0x63, 0x50, 0x14]), // L* 34.8
    (1.0, [0x4C, 0x3C, 0x00]),   // L* 26.0
];

/// Interpolate piecewise linearly between sorted color stops in encoded sRGB.
/// A NaN fraction takes `nan_fraction`.
fn ramp(fraction: f64, nan_fraction: f64, stops: &[(f64, [u8; 3])]) -> [u8; 3] {
    let f = if fraction.is_nan() {
        nan_fraction
    } else {
        fraction.clamp(0.0, 1.0)
    };
    for pair in stops.windows(2) {
        let ((a, ca), (b, cb)) = (pair[0], pair[1]);
        if f <= b {
            let t = if b > a { (f - a) / (b - a) } else { 0.0 };
            return std::array::from_fn(|i| {
                (ca[i] as f64 * (1.0 - t) + cb[i] as f64 * t).round() as u8
            });
        }
    }
    stops[stops.len() - 1].1
}

/// Format three bytes as a CSS hexadecimal color.
pub(crate) fn hex([r, g, b]: [u8; 3]) -> String {
    format!("#{r:02x}{g:02x}{b:02x}")
}

/// Return the text color of a series color: `color` itself when its contrast with the white
/// background is at least 4.5:1, otherwise the lightest color of the same hue and saturation
/// (in the hue-lightness-saturation model) that reaches 4.5:1.
///
/// 4.5:1 is the Web Content Accessibility Guidelines (WCAG) 2 minimum for text below 18 points:
/// the contrast is `(L1 + 0.05) / (L2 + 0.05)` of the relative luminances `L` of the two colors.
/// A light series color, such as periwinkle (#8888EE, 3.1:1), keeps its hue in the label and
/// becomes #6666E9. Marks keep the series color; only text takes the darker tint.
pub(crate) fn readable_text_color(color: [u8; 3]) -> [u8; 3] {
    let channel = |v: f64| {
        if v <= 0.03928 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let contrast = |c: [f64; 3]| {
        let luminance = 0.2126 * channel(c[0]) + 0.7152 * channel(c[1]) + 0.0722 * channel(c[2]);
        1.05 / (luminance + 0.05)
    };
    let rgb = color.map(|v| f64::from(v) / 255.0);
    if contrast(rgb) >= 4.5 {
        return color;
    }
    // Hue, lightness, and saturation of the color.
    let (high, low) = (
        rgb.iter().copied().fold(0.0, f64::max),
        rgb.iter().copied().fold(1.0, f64::min),
    );
    let lightness = 0.5 * (high + low);
    let spread = high - low;
    let saturation = if spread == 0.0 {
        0.0
    } else {
        spread / (1.0 - (2.0 * lightness - 1.0).abs())
    };
    let hue = if spread == 0.0 {
        0.0
    } else if high == rgb[0] {
        60.0 * ((rgb[1] - rgb[2]) / spread).rem_euclid(6.0)
    } else if high == rgb[1] {
        60.0 * ((rgb[2] - rgb[0]) / spread + 2.0)
    } else {
        60.0 * ((rgb[0] - rgb[1]) / spread + 4.0)
    };
    let from_lightness = |l: f64| {
        let chroma = (1.0 - (2.0 * l - 1.0).abs()) * saturation;
        let x = chroma * (1.0 - ((hue / 60.0).rem_euclid(2.0) - 1.0).abs());
        let m = l - 0.5 * chroma;
        let [r, g, b] = match (hue / 60.0) as u32 {
            0 => [chroma, x, 0.0],
            1 => [x, chroma, 0.0],
            2 => [0.0, chroma, x],
            3 => [0.0, x, chroma],
            4 => [x, 0.0, chroma],
            _ => [chroma, 0.0, x],
        };
        [r + m, g + m, b + m].map(|v| (v * 255.0).round() / 255.0)
    };
    // Lightness steps of 0.001 down to black, which has the contrast 21:1.
    let mut step = (lightness * 1000.0).round() as u32;
    while step > 0 {
        step -= 1;
        let candidate = from_lightness(f64::from(step) / 1000.0);
        if contrast(candidate) >= 4.5 {
            return candidate.map(|v| (v * 255.0).round() as u8);
        }
    }
    [0, 0, 0]
}
