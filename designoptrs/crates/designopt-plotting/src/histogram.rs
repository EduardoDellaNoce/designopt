// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Histograms of observed values: bin edges, counts, and their figure.

use crate::diagnostic::label_check;
use crate::frame::{Handle, LegendEntry, count_note, require_linear_scales};
use crate::overlay::scaled_dash;
use crate::style::{BACKGROUND, BLUE, FONT_FAMILY, MUTED_TEXT, NEUTRAL_COLOR, TEXT, hex};
use crate::{
    AxesOptions, Axis, Canvas, Decor, FigureOptions, LinePattern, Result, SvgPlot, invalid,
};
use std::fmt::Write;

/// Largest number of bins of [`HistogramBins::Equal`] and [`HistogramBins::Integers`].
const MAX_BINS: usize = 1_000_000;

/// Magnitude 2^52, at and above which `v - 0.5` or `v + 0.5` is not exact for an integer `v`: there the
/// spacing of double-precision numbers reaches one.
const EXACT_HALF_LIMIT: f64 = 4_503_599_627_370_496.0;

/// Width of the marker lines of [`histogram_svg`] in pixels (1.5 points at 100 pixels per inch).
const MARKER_WIDTH: f64 = 2.1;

/// The bin rule of a histogram.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HistogramBins {
    /// `min(10, max(1, ceil(sqrt(n))))` equal-width bins, `n` the finite value count.
    #[default]
    Auto,
    /// The given number of equal-width bins (at least one).
    Equal(usize),
    /// Unit-width bins centered on the integers from the smallest to the largest value. Every
    /// finite value must be an integer.
    Integers,
}

/// Bin edges and counts of the finite values of a histogram.
#[derive(Clone, Debug, PartialEq)]
pub struct HistogramCounts {
    /// Bin edges in increasing order, one more than the bins; empty without a finite value.
    pub edges: Vec<f64>,
    /// Number of finite values in each bin; empty without a finite value.
    pub counts: Vec<usize>,
    /// Number of finite values, the sum of `counts`.
    pub finite: usize,
    /// Number of nonfinite values (NaN or infinite), which no bin holds.
    pub skipped: usize,
}

/// One vertical marker line of [`histogram_svg`], such as a best value or a median.
#[derive(Clone, Debug)]
pub struct HistogramMarker {
    /// Position on the value axis. A nonfinite value draws nothing and gives no legend entry.
    pub value: f64,
    /// Legend text; empty text gives no legend entry.
    pub label: String,
    /// Draw the line dashed (true) or solid (false).
    pub dashed: bool,
}

/// Sort the finite values into bins and count them, with the rules of `numpy.histogram`.
///
/// A histogram estimates how observed values are distributed. Equal-width bins span the range of
/// the values. Every finite value is counted exactly once, also a value on an edge. Counts of
/// integer data, such as a number of assignments, need unit bins centered on the integers
/// ([`HistogramBins::Integers`]); equal-width bins of another width would merge or split integers.
///
/// Bin rules, with `lo` and `hi` the smallest and largest finite value:
/// - [`HistogramBins::Auto`] and [`HistogramBins::Equal`] use `k` equal-width bins over `[lo, hi]`.
///   A single distinct value uses the range `[lo - 0.5, hi + 0.5]`. The `k + 1` edges follow
///   `numpy.linspace`: `step = (hi - lo) / k`, `edges[i] = lo + i * step` for `i < k`, and
///   `edges[k] = hi` exactly. So the counts equal those of `numpy.histogram`.
/// - [`HistogramBins::Integers`] uses the edges `lo - 0.5, lo + 0.5, ..., hi + 0.5`.
/// - A value `v` belongs to bin `i` when `edges[i] <= v < edges[i + 1]`. The last bin also holds
///   `v == hi`.
///
/// Input: any values. Nonfinite values are counted in `skipped` and fall into no bin. Output: the
/// edges and counts of the finite values; both are empty without a finite value.
///
/// Numerical domain: the span `hi - lo` must be finite, with at most one million bins. The edges
/// must strictly increase in floating point, as `numpy.histogram` also requires. So an equal-width
/// bin must be wider than the spacing of doubles near its edges. For example, one value `v` in one
/// bin gets the distinct edges `v ± 0.5` for magnitudes below 2^52 (about 4.5e15), but at 1e16
/// both edges round to `v`. [`HistogramBins::Integers`] needs magnitudes below 2^52, where every
/// half-integer edge is exact.
///
/// # Errors
///
/// `InvalidInput` for:
/// - `Equal(0)`;
/// - `Integers` with a finite value that is not an integer, or with a magnitude of 2^52 or more;
/// - a span `hi - lo` that overflows;
/// - more than one million bins;
/// - equal-width edges that do not strictly increase.
pub fn histogram_counts(values: &[f64], bins: HistogramBins) -> Result<HistogramCounts> {
    if bins == HistogramBins::Equal(0) {
        return Err(invalid("equal-width histograms need at least one bin"));
    }
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let skipped = values.len() - finite.len();
    if bins == HistogramBins::Integers && finite.iter().any(|v| v.fract() != 0.0) {
        return Err(invalid("integer bins need integer values"));
    }
    if finite.is_empty() {
        return Ok(HistogramCounts {
            edges: Vec::new(),
            counts: Vec::new(),
            finite: 0,
            skipped,
        });
    }
    let lo = finite.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !(hi - lo).is_finite() {
        return Err(invalid("histogram values span a range that is not finite"));
    }
    let edges: Vec<f64> = match bins {
        HistogramBins::Integers => {
            if lo.abs().max(hi.abs()) >= EXACT_HALF_LIMIT {
                return Err(invalid(
                    "integer bins need values of magnitude below 2^52, where the half-integer edges are exact",
                ));
            }
            // numpy.arange(lo - 0.5, hi + 1.5, 1.0): start + i * step.
            let bins = hi - lo + 1.0;
            if bins > MAX_BINS as f64 {
                return Err(invalid("a histogram accepts at most one million bins"));
            }
            (0..=bins as usize).map(|i| (lo - 0.5) + i as f64).collect()
        }
        HistogramBins::Auto | HistogramBins::Equal(_) => {
            let k = match bins {
                HistogramBins::Equal(k) => k,
                _ => ((finite.len() as f64).sqrt().ceil() as usize).clamp(1, 10),
            };
            if k > MAX_BINS {
                return Err(invalid("a histogram accepts at most one million bins"));
            }
            let (low, high) = if lo == hi {
                (lo - 0.5, hi + 0.5)
            } else {
                (lo, hi)
            };
            // numpy.linspace(low, high, k + 1): the last edge is exactly `high`.
            let step = (high - low) / k as f64;
            let edges: Vec<f64> = (0..=k)
                .map(|i| if i == k { high } else { low + i as f64 * step })
                .collect();
            // Near large values the spacing of doubles can exceed the bin width, so two edges round to the
            // same number and a bin gets zero width. numpy.histogram rejects such bins as well.
            if edges.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(invalid(&format!(
                    "cannot create {k} histogram bins of positive width over this value range: two bin edges coincide in floating point"
                )));
            }
            edges
        }
    };
    let bins = edges.len() - 1;
    let mut counts = vec![0usize; bins];
    for &value in &finite {
        // The number of edges at or below the value, minus one, is the bin of `edges[i] <= v < edges[i + 1]`;
        // the largest value falls on the last edge and belongs to the last bin.
        let index = edges
            .partition_point(|edge| *edge <= value)
            .saturating_sub(1);
        counts[index.min(bins - 1)] += 1;
    }
    Ok(HistogramCounts {
        edges,
        counts,
        finite: finite.len(),
        skipped,
    })
}

/// Draw a histogram of the finite values as bars, with optional vertical marker lines.
///
/// Inputs: `values` (any values; nonfinite values are counted and omitted), `bins` the bin rule of
/// [`histogram_counts`], `markers` the vertical lines, `figure` the size and texts, and `axes` the
/// axis labels and limits. `figure.interpreter` applies to the title, the axis labels, and the
/// legend labels.
///
/// Output: an [`SvgPlot`] whose `plotted` counts the finite values and whose `skipped` counts the
/// nonfinite ones. The bars are [`crate::style::BLUE`] with white edges, one per bin with a nonzero
/// count. Each marker with a finite value is a vertical 2.1-pixel line in
/// [`crate::style::NEUTRAL_COLOR`], solid or dashed, over the bars. A labeled marker is named in the
/// legend above the axes. The horizontal axis covers the bin edges and the finite marker values with
/// 4 % margins. The vertical axis runs from zero to 1.05 times the largest count. Explicit limits
/// replace them and clip. Without a finite value, the figure shows the centered note
/// `No finite results` and no axes, with `plotted = 0`.
///
/// # Errors
///
/// `InvalidInput` for:
/// - the errors of [`FigureOptions::validate`] or [`AxesOptions::validate`];
/// - a scale that is not linear (also without a finite value);
/// - more values than `figure.max_points`;
/// - more than 64 markers;
/// - a marker label longer than 4096 bytes or with invalid XML characters;
/// - the errors of [`histogram_counts`] and the layout errors of the crate.
pub fn histogram_svg(
    values: &[f64],
    bins: HistogramBins,
    markers: &[HistogramMarker],
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    require_linear_scales(axes)?;
    if values.len() > figure.max_points {
        return Err(invalid("histogram values exceed max_points"));
    }
    if markers.len() > 64 {
        return Err(invalid("a histogram accepts at most 64 markers"));
    }
    for marker in markers {
        label_check(&marker.label)?;
    }
    let histogram = histogram_counts(values, bins)?;
    let text = figure.text();
    if histogram.finite == 0 {
        // No bar and no axis to show: the panel says so in place of empty axes.
        let (width, height) = (f64::from(figure.width), f64::from(figure.height));
        let mut svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" font-size=\"{}\" fill=\"{TEXT}\">",
            figure.width,
            figure.height,
            figure.width,
            figure.height,
            crate::figure_name(&figure.title, || format!("Histogram of {}", axes.x_label)),
            text.axes
        );
        if !figure.title.is_empty() {
            write!(
                svg,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"{}\">{}</text>",
                width / 2.0,
                8.0 + text.title + 4.0,
                text.title,
                text.markup(&figure.title)
            )
            .unwrap();
        }
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">No finite results</text><text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{}</text></g></svg>",
            width / 2.0,
            height / 2.0,
            text.legend,
            width / 2.0,
            height - 7.0,
            text.legend,
            count_note("values", 0, histogram.skipped)
        )
        .unwrap();
        return Ok(SvgPlot {
            svg: crate::coordinate_band::bound_coordinates(svg),
            plotted: 0,
            skipped: histogram.skipped,
            hidden_back_faces: 0,
        });
    }
    let shown: Vec<&HistogramMarker> = markers.iter().filter(|m| m.value.is_finite()).collect();
    let dash = |marker: &HistogramMarker| {
        marker
            .dashed
            .then(|| scaled_dash(LinePattern::Dashed, MARKER_WIDTH))
            .flatten()
    };
    let legend = shown
        .iter()
        .filter(|marker| !marker.label.is_empty())
        .map(|marker| LegendEntry {
            text: text.markup(&marker.label),
            handle: Handle::PatternLine {
                color: NEUTRAL_COLOR,
                width: MARKER_WIDTH,
                dash: dash(marker),
            },
        })
        .collect();
    let edges = &histogram.edges;
    let x = match axes.x_limits {
        Some((low, high)) => Axis { low, high },
        None => Axis::from_values(
            [edges[0], edges[edges.len() - 1]]
                .into_iter()
                .chain(shown.iter().map(|marker| marker.value)),
            None,
        )
        .padded(0.04),
    };
    let largest = histogram.counts.iter().copied().max().unwrap_or(0) as f64;
    let y = match axes.y_limits {
        Some((low, high)) => Axis { low, high },
        None => Axis {
            low: 0.0,
            high: 1.05 * largest,
        },
    };
    let decor = Decor {
        legend,
        items: "values",
        // The axes above are complete: the bars start on the zero line.
        pad: false,
        ..Decor::default()
    };
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    for (bin, &count) in histogram.counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let (left, top) = canvas.point(edges[bin], count as f64);
        let (right, bottom) = canvas.point(edges[bin + 1], 0.0);
        write!(
            canvas.svg,
            "<rect x=\"{left:.3}\" y=\"{top:.3}\" width=\"{:.3}\" height=\"{:.3}\" fill=\"{}\" stroke=\"#ffffff\" stroke-width=\"1\"/>",
            (right - left).max(0.0),
            (bottom - top).max(0.0),
            hex(BLUE)
        )
        .unwrap();
    }
    let (top, bottom) = (canvas.top, canvas.top + canvas.height);
    for marker in &shown {
        let (position, _) = canvas.point(marker.value, 0.0);
        write!(
            canvas.svg,
            "<path d=\"M{position:.3},{top:.3}V{bottom:.3}\" stroke=\"{}\" stroke-width=\"{MARKER_WIDTH}\" fill=\"none\"{}/>",
            hex(NEUTRAL_COLOR),
            dash(marker)
                .map(|d| format!(" stroke-dasharray=\"{d}\""))
                .unwrap_or_default()
        )
        .unwrap();
    }
    Ok(canvas.finish(histogram.finite, histogram.skipped))
}
