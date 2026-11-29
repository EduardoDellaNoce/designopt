// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Coordinate band of finished SVG documents: drawn coordinates stay near the canvas.
//!
//! Behavior: [`bound_coordinates`] reads a finished SVG document and returns it with every drawn
//! coordinate near the canvas. The canvas is the root view box `[0, W] x [0, H]`, and `S` is its
//! larger side, `max(W, H)`. The outer band is the canvas widened by `2 S` on every side, and the
//! inner band is the canvas widened by `S`. An element changes only when one of its coordinates lies
//! outside the outer band, so a document without such a coordinate comes back byte for byte. A
//! changed element keeps its visible part exactly:
//! - A path is clipped to the inner band. Each subpath stays one subpath: the part outside the band
//!   is replaced by a piece of the band edge (see Theory). A subpath completely outside the band is
//!   removed, and so is an element without a remaining subpath. The new path data holds absolute
//!   `M`, `L`, and `Z` commands with at most three decimals.
//! - A line, polyline, or polygon becomes a clipped path. A rectangle is cut to the inner band; a
//!   dashed one becomes a clipped path.
//! - A circle, an ellipse, a rectangle, or a text that cannot reach the inner band is removed.
//!
//! Theory: a data value far outside the axis limits maps to a pixel coordinate far outside the
//! canvas. A measure ratio of 1.93e10 on an axis from 0 to 10.85, for example, lies at y = -3.3e11 px.
//! The clip path of the data area hides that part, so the picture is right, but a renderer that
//! computes in 32-bit floats cannot draw it. Near 3.3e11, neighboring 32-bit floats lie 32768 px
//! apart, and a dashed segment of that length has about 10^10 dashes. The renderer `resvg` gave up
//! the dashes of such a segment and then panicked in `tiny-skia`.
//!
//! The root viewport clips every drawing to the canvas. A change at least `S` (240 px or more) away
//! from the canvas does not change a pixel, because the strokes, joins, caps, markers, and texts of
//! this crate reach only a few pixels around their geometry.
//!
//! Clipping follows the Sutherland-Hodgman algorithm. It clips each subpath against the four
//! half-planes of the inner band in turn. The part of a subpath outside one half-plane (an
//! excursion) leaves the half-plane at an exit point and comes back at an entry point; both points
//! lie on the boundary line. The algorithm replaces the excursion by the straight piece of the
//! boundary line from the exit point to the entry point. The excursion and the reversed replacement
//! form a closed loop in the outer half-plane. That half-plane is convex, so the loop does not wind
//! around a point of the inner half-plane. The winding number of each point inside the band stays
//! the same, and therefore the filled area stays the same under both fill rules. A straight segment
//! that crosses the boundary keeps its inner part exactly, because the crossing point lies on the
//! segment.
//!
//! A dash pattern starts again at each subpath, and the dash phase at a point is the stroked length
//! from the start of its subpath. A replacement is shorter than its excursion, so it would shift
//! every later dash. The pass keeps the phase: the replacement runs past the entry point by
//! `delta / 2` and back, with `delta = (excursion length - replacement length) mod period`. The two
//! lengths then differ by a whole number of dash periods. A subpath that starts outside begins
//! `stroked length to the first entry point mod period` before that point, on the entering segment.
//! These corrections lie less than one dash period outside the inner band, so they stay in the
//! outer band for every dash period below `S`, and a second pass changes nothing.
//!
//! The fill of an open subpath closes it with a straight segment that the stroke does not draw. For
//! an open subpath with three or more points that is both filled and stroked, the pass writes two
//! elements: the closed fill outline without stroke, then the open stroke line without fill. A
//! `paint-order` that starts with `stroke` reverses the two, and an `opacity` moves to a group
//! around them, so the two elements composite as the one element did.
//!
//! Limits: the pass reads presentation attributes, not `style` attributes or style sheets. It reads
//! the path commands M, L, H, V, and Z (absolute and relative), the commands of this crate. It copies
//! unchanged: a path with another command, an element under a `transform` (texts with translations
//! and rotations excepted), the content of a nested `<svg>` that scales its view box, a dash pattern
//! with units, a rounded rectangle that reaches the inner band, a circle or ellipse that reaches
//! the inner band from outside the outer band, and path data with a number beyond the finite range of
//! 64-bit floats (such as `1e400`). No figure of this crate draws one of these.
//!
//! Numeric domain: coordinates are finite 64-bit floats of any magnitude up to `f64::MAX`. The pass
//! finds each crossing of a segment with a band edge in double-double arithmetic (see
//! `HalfPlane::crossing`). For endpoints up to about 1e28 px from the canvas, also far apart and on
//! opposite sides of it, the visible part lies within 0.01 px of the exact line. Measured on 24,000
//! random lines y = k x per magnitude, with exact endpoints and k = 3, 0.5, -1.75, 64, 1/64, and
//! -7.125, the largest distance of a crossing from the exact line was 7e-13 px for endpoints up to
//! 1e20, 5e-9 px up to 1e24, 4e-5 px up to 1e28, 5e-3 px up to 1e30, and 0.5 px up to 1e32: about
//! 4e-33 times the endpoint distance, in line with the 106 significant bits (2^-106 = 1.2e-32).
//! Beyond that range, the output stays finite and bounded, without NaN, but its position is best
//! effort. Written points add the rounding to three decimals, at most 0.0005 px per coordinate. The
//! dash phase after an excursion has the precision of its stroked length in 64-bit floats, about
//! 1.1e-16 times that length: 0.001 px up to an excursion of 9e12 px. When that length overflows to
//! infinity, the pass leaves out only the dash correction. No written number is infinite or NaN.

use std::fmt::Write as _;

/// Margin of the inner band in figure sizes: clipped geometry ends this far outside the canvas.
const INNER_MARGIN: f64 = 1.0;
/// Margin of the outer band in figure sizes: only an element with a coordinate beyond it changes.
const OUTER_MARGIN: f64 = 2.0;

/// Return `svg` with every drawn coordinate in the band around its canvas (see the module documentation).
///
/// Input: a complete SVG document whose root `<svg>` element has a numeric `viewBox` or numeric `width` and
/// `height`. Output: the same text when no coordinate lies outside the outer band, or when the root size cannot be
/// read; otherwise the text with the changed elements replaced. Changed path data uses at most three decimals.
pub(crate) fn bound_coordinates(svg: String) -> String {
    match bounded(&svg) {
        Some(changed) => changed,
        None => svg,
    }
}

/// Return the document with the out-of-band elements replaced, or `None` when no element changes.
///
/// The scan copies the text between changed elements unchanged. It tracks the inherited style of the open
/// containers (`g`, `svg`, `a`, and others) and skips definitions, which hold no drawn coordinates of the canvas.
fn bounded(svg: &str) -> Option<String> {
    let mut out: Option<String> = None;
    let mut copied = 0;
    let mut stack: Vec<Style> = Vec::new();
    let mut root: Option<Bands> = None;
    let mut pos = 0;
    while let Some(found) = svg[pos..].find('<') {
        let start = pos + found;
        let rest = &svg[start..];
        if let Some(comment) = rest.strip_prefix("<!--") {
            pos = start + 4 + comment.find("-->")? + 3;
            continue;
        }
        if rest.starts_with("</") {
            stack.pop();
            pos = start + rest.find('>')? + 1;
            continue;
        }
        if rest.starts_with("<?") || rest.starts_with("<!") {
            pos = start + rest.find('>')? + 1;
            continue;
        }
        let tag = Tag::read(svg, start)?;
        let parent = stack.last().copied();
        match tag.name {
            "svg" => {
                let style = match (parent, root) {
                    (Some(parent), Some(_)) => parent.nested_viewport(&tag),
                    _ => {
                        root = Some(Bands::of_root(&tag)?);
                        Style::ROOT
                    }
                };
                if !tag.self_closing {
                    stack.push(style.with(&tag));
                }
            }
            "defs" | "pattern" | "clipPath" | "mask" | "marker" | "symbol" | "title" | "desc"
            | "style" | "script" | "metadata" | "foreignObject" => {
                pos = tag.element_end(svg)?;
                continue;
            }
            "path" | "rect" | "circle" | "ellipse" | "line" | "polyline" | "polygon" | "text" => {
                let end = tag.element_end(svg)?;
                if let (Some(parent), Some(root)) = (parent, root)
                    && !parent.foreign
                    && let Some(replacement) =
                        bound_element(svg, &tag, end, parent, &root.shifted(parent.origin))
                {
                    let text = out.get_or_insert_with(|| String::with_capacity(svg.len()));
                    text.push_str(&svg[copied..start]);
                    text.push_str(&replacement);
                    copied = end;
                }
                pos = end;
                continue;
            }
            _ => {
                if !tag.self_closing {
                    stack.push(parent.unwrap_or(Style::ROOT).with(&tag));
                }
            }
        }
        pos = tag.end;
    }
    let mut text = out?;
    text.push_str(&svg[copied..]);
    Some(text)
}

/// Return the replacement of one drawn element, `Some("")` to remove it, or `None` to keep it.
///
/// Inputs: the document, the start tag, the end of the element (after its end tag), the inherited style, and the
/// bands in the coordinates of the element. Output: see the module documentation. The function reads the style of
/// the element only for an element outside the outer band, so an element in the band costs one geometry check.
fn bound_element(
    svg: &str,
    tag: &Tag<'_>,
    end: usize,
    parent: Style,
    bands: &Bands,
) -> Option<String> {
    let number = |name: &str, default: f64| match tag.attribute(name) {
        Some(value) => plain_number(value),
        None => Some(default),
    };
    // The style of an element outside the outer band; `None` when its frame or dash pattern is unknown.
    let style = || Some(parent.with(tag)).filter(|style| !style.foreign);
    match tag.name {
        "path" => {
            let d = tag.attribute("d")?;
            let mut outside = false;
            walk_path(d, |step| {
                if let Step::Move(p) | Step::Line(p) = step {
                    outside |= !bands.outer.contains(p);
                }
            })?;
            if !outside {
                return None;
            }
            let subpaths = subpaths(d)?;
            Some(write_clipped(
                svg,
                tag,
                end,
                &style()?,
                bands,
                &subpaths,
                &["d"],
            ))
        }
        "line" => {
            let points = vec![
                [number("x1", 0.0)?, number("y1", 0.0)?],
                [number("x2", 0.0)?, number("y2", 0.0)?],
            ];
            if points.iter().all(|&p| bands.outer.contains(p)) {
                return None;
            }
            let subpath = Subpath {
                points,
                closed: false,
            };
            Some(write_clipped(
                svg,
                tag,
                end,
                &style()?,
                bands,
                &[subpath],
                &["x1", "y1", "x2", "y2"],
            ))
        }
        "polyline" | "polygon" => {
            let points = point_list(tag.attribute("points")?)?;
            if points.iter().all(|&p| bands.outer.contains(p)) {
                return None;
            }
            let subpath = Subpath {
                points,
                closed: tag.name == "polygon",
            };
            Some(write_clipped(
                svg,
                tag,
                end,
                &style()?,
                bands,
                &[subpath],
                &["points"],
            ))
        }
        "rect" => {
            let (x, y) = (number("x", 0.0)?, number("y", 0.0)?);
            let (width, height) = (
                plain_number(tag.attribute("width")?)?,
                plain_number(tag.attribute("height")?)?,
            );
            let area = Rect {
                x: [x, x + width],
                y: [y, y + height],
            };
            if !(width > 0.0 && height > 0.0) || bands.outer.contains_rect(area) {
                return None;
            }
            let style = style()?;
            if !area.intersects(bands.inner) {
                return Some(String::new());
            }
            let rounded = [number("rx", 0.0), number("ry", 0.0)];
            if rounded.iter().any(|r| *r != Some(0.0)) {
                return None;
            }
            if style.stroked && style.period.is_some() {
                // The stroke of a rectangle starts at (x, y) and runs clockwise: the same path as this ring.
                let ring = Subpath {
                    points: vec![
                        [x, y],
                        [x + width, y],
                        [x + width, y + height],
                        [x, y + height],
                    ],
                    closed: true,
                };
                let geometry = ["x", "y", "width", "height", "rx", "ry"];
                return Some(write_clipped(
                    svg,
                    tag,
                    end,
                    &style,
                    bands,
                    &[ring],
                    &geometry,
                ));
            }
            let cut = area.intersection(bands.inner);
            let values =
                [cut.x[0], cut.y[0], cut.x[1] - cut.x[0], cut.y[1] - cut.y[0]].map(format_number);
            let replaced = [
                ("x", values[0].as_str()),
                ("y", values[1].as_str()),
                ("width", values[2].as_str()),
                ("height", values[3].as_str()),
            ];
            Some(format!(
                "{}{}",
                start_tag(tag.name, tag.body, &replaced, &[], tag.self_closing),
                &svg[tag.end..end]
            ))
        }
        "circle" | "ellipse" => {
            let center = [number("cx", 0.0)?, number("cy", 0.0)?];
            let radius = if tag.name == "circle" {
                number("r", 0.0)?
            } else {
                number("rx", 0.0)?.max(number("ry", 0.0)?)
            };
            let area = Rect {
                x: [center[0] - radius, center[0] + radius],
                y: [center[1] - radius, center[1] + radius],
            };
            if bands.outer.contains_rect(area) {
                return None;
            }
            style()?;
            // A circle that reaches the inner band from outside the outer band stays unchanged (see Limits).
            (!area.intersects(bands.inner)).then(String::new)
        }
        "text" => {
            let anchor = text_anchor(tag)?;
            if bands.outer.contains(anchor) {
                return None;
            }
            let style = style()?;
            // A text line reaches at most two font sizes per character, plus two for its height, baseline shifts,
            // and outline, from its anchor.
            let characters = text_content_length(&svg[tag.end..end]) as f64;
            let reach = style.font_size * (2.0 * characters + 2.0);
            (bands.inner.distance(anchor) > reach).then(String::new)
        }
        _ => None,
    }
}

/// Write the clipped geometry of an element as one path element, as a fill and a stroke path, or as nothing.
///
/// Inputs: the document, the start tag, the element end, the element style, the bands, the subpaths of the
/// element geometry, and the geometry attributes that the new `d` attribute replaces. Output: the replacement
/// text (empty when no subpath remains). A renamed element (a line, rectangle, or polygon) gets the end tag
/// `</path>`; its children, such as a `<title>`, stay.
fn write_clipped(
    svg: &str,
    tag: &Tag<'_>,
    end: usize,
    style: &Style,
    bands: &Bands,
    subpaths: &[Subpath],
    geometry: &[&str],
) -> String {
    let stroke_period = if style.stroked { style.period } else { None };
    let mut fill: Vec<Subpath> = Vec::new();
    let mut stroke: Vec<Subpath> = Vec::new();
    let mut split = false;
    for subpath in subpaths {
        if subpath.points.iter().all(|&p| bands.outer.contains(p)) {
            fill.push(subpath.clone());
            stroke.push(subpath.clone());
            continue;
        }
        // The fill closes an open subpath of three or more points, which the stroke does not draw.
        let fillable = style.filled && !subpath.closed && subpath.points.len() >= 3;
        if fillable && style.stroked {
            split = true;
            fill.extend(clip_subpath(&subpath.points, true, bands.inner, None));
            stroke.extend(clip_subpath(
                &subpath.points,
                false,
                bands.inner,
                stroke_period,
            ));
        } else {
            let clipped = clip_subpath(
                &subpath.points,
                subpath.closed || fillable,
                bands.inner,
                stroke_period,
            );
            fill.extend(clipped.clone());
            stroke.extend(clipped);
        }
    }
    let children = &svg[tag.end..end];
    let inner = if tag.self_closing {
        ""
    } else {
        // The children end before the end tag `</name>`.
        &children[..children.rfind("</").unwrap_or(children.len())]
    };
    let element =
        |subpaths: &[Subpath], replaced: &[(&str, &str)], removed: &[&str], children: &str| {
            let d = path_data(subpaths);
            let mut replaced = replaced.to_vec();
            replaced.push(("d", &d));
            let removed: Vec<&str> = geometry.iter().chain(removed).copied().collect();
            if children.is_empty() {
                start_tag("path", tag.body, &replaced, &removed, true)
            } else {
                format!(
                    "{}{children}</path>",
                    start_tag("path", tag.body, &replaced, &removed, false)
                )
            }
        };
    if !split {
        if fill.is_empty() {
            return String::new();
        }
        return element(&fill, &[], &[], inner);
    }
    let fill_element = if fill.is_empty() {
        String::new()
    } else {
        element(&fill, &[("stroke", "none")], &["opacity"], "")
    };
    let stroke_element = if stroke.is_empty() {
        String::new()
    } else {
        element(&stroke, &[("fill", "none")], &["opacity"], inner)
    };
    let stroke_first = tag
        .attribute("paint-order")
        .is_some_and(|order| order.trim_start().starts_with("stroke"));
    let pair = if stroke_first {
        stroke_element + &fill_element
    } else {
        fill_element + &stroke_element
    };
    match tag.attribute("opacity") {
        Some(opacity) if !pair.is_empty() => format!("<g opacity=\"{opacity}\">{pair}</g>"),
        _ => pair,
    }
}

/// Clip one subpath to `band` against its four half-planes in turn (Sutherland-Hodgman).
///
/// Inputs: the absolute points, whether the subpath is a closed ring, the band, and the dash period of the stroke
/// (`None` for a solid or missing stroke). Output: zero or one clipped subpath with at least two points.
fn clip_subpath(
    points: &[[f64; 2]],
    closed: bool,
    band: Rect,
    period: Option<f64>,
) -> Option<Subpath> {
    let mut current = points.to_vec();
    for plane in band.planes() {
        if current.len() < 2 {
            break;
        }
        current = if closed {
            clip_ring(&current, plane, period)
        } else {
            clip_line(&current, plane, period)
        };
    }
    (current.len() >= 2).then_some(Subpath {
        points: current,
        closed,
    })
}

/// Clip an open subpath (a polyline) against one half-plane.
///
/// Behavior: points inside stay. A part outside at the start is cut off; with a dash period, the line then starts
/// `stroked length mod period` before the first entry point, on the entering segment, so later dashes keep their
/// phase. A part outside at the end is cut off at the last exit point. A part outside between an exit and an entry
/// point becomes the boundary piece between the two points, with the dash correction of the module documentation.
/// Output: the clipped points, empty when no point is inside.
fn clip_line(points: &[[f64; 2]], plane: HalfPlane, period: Option<f64>) -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity(points.len() + 4);
    // The exit point of the current excursion (`None` for an excursion at the start) and its stroked length.
    let mut excursion: Option<(Option<[f64; 2]>, f64)> = None;
    if plane.inside(points[0]) {
        out.push(points[0]);
    } else {
        excursion = Some((None, 0.0));
    }
    for pair in points.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        match (plane.inside(a), plane.inside(b)) {
            (true, true) => push_point(&mut out, b),
            (true, false) => {
                let exit = plane.crossing(a, b);
                push_point(&mut out, exit);
                excursion = Some((Some(exit), distance(exit, b)));
            }
            (false, false) => {
                if let Some((_, length)) = excursion.as_mut() {
                    *length += distance(a, b);
                }
            }
            (false, true) => {
                let entry = plane.crossing(b, a);
                let (exit, length) = excursion.take().unwrap_or((None, 0.0));
                let length = length + distance(a, entry);
                if let Some(period) = period {
                    match exit {
                        None => {
                            // An infinite length (an overflow) gives NaN here; the line then starts at the entry.
                            let delta = length.rem_euclid(period);
                            if delta.is_finite() && delta > 0.0 {
                                push_point(
                                    &mut out,
                                    along(entry, direction(b, a, plane.direction()), delta),
                                );
                            }
                        }
                        Some(exit) => push_dash_turn(&mut out, exit, entry, length, period, plane),
                    }
                }
                push_point(&mut out, entry);
                push_point(&mut out, b);
            }
        }
    }
    out
}

/// Clip a closed subpath (a ring) against one half-plane.
///
/// Behavior: points inside stay, and each excursion becomes the boundary piece from its exit point to its entry
/// point, with the dash correction of the module documentation. A ring that starts outside starts again at its last
/// exit point; the correction of its first entry point then uses the stroked length from the old start.
/// Output: the clipped ring, empty when no point is inside.
fn clip_ring(points: &[[f64; 2]], plane: HalfPlane, period: Option<f64>) -> Vec<[f64; 2]> {
    let count = points.len();
    let inside: Vec<bool> = points.iter().map(|&p| plane.inside(p)).collect();
    if inside.iter().all(|&i| i) {
        return points.to_vec();
    }
    if !inside.iter().any(|&i| i) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count + 4);
    let mut excursion: Option<(Option<[f64; 2]>, f64)> = None;
    // The first entry point of a ring that starts outside, and the stroked length from the start to it.
    let mut first_entry: Option<([f64; 2], f64)> = None;
    if inside[0] {
        out.push(points[0]);
    } else {
        excursion = Some((None, 0.0));
    }
    for i in 0..count {
        let (a, b) = (points[i], points[(i + 1) % count]);
        // The last edge returns to the start, which the ring already holds when it is inside.
        let last = i + 1 == count;
        match (inside[i], inside[(i + 1) % count]) {
            (true, true) => {
                if !last {
                    push_point(&mut out, b);
                }
            }
            (true, false) => {
                let exit = plane.crossing(a, b);
                push_point(&mut out, exit);
                excursion = Some((Some(exit), distance(exit, b)));
            }
            (false, false) => {
                if let Some((_, length)) = excursion.as_mut() {
                    *length += distance(a, b);
                }
            }
            (false, true) => {
                let entry = plane.crossing(b, a);
                let (exit, length) = excursion.take().unwrap_or((None, 0.0));
                let length = length + distance(a, entry);
                match (exit, period) {
                    (None, _) => first_entry = Some((entry, length)),
                    (Some(exit), Some(period)) => {
                        push_dash_turn(&mut out, exit, entry, length, period, plane)
                    }
                    (Some(_), None) => {}
                }
                push_point(&mut out, entry);
                if !last {
                    push_point(&mut out, b);
                }
            }
        }
    }
    let Some((entry, length)) = first_entry else {
        return out;
    };
    // The ring started outside, so it ends outside, after its last exit point. That point starts the new ring.
    let Some((Some(exit), _)) = excursion else {
        return out;
    };
    if out.last() == Some(&exit) {
        out.pop();
    }
    let mut ring = Vec::with_capacity(out.len() + 2);
    ring.push(exit);
    if let Some(period) = period {
        push_dash_turn(&mut ring, exit, entry, length, period, plane);
    }
    ring.extend(out);
    ring
}

/// Push the turn point that keeps the dash phase across a replaced excursion.
///
/// Inputs: the points so far (ending at `exit`), the exit and entry points of the excursion, its stroked length,
/// the dash period, and the half-plane. Behavior: with `delta = (length - |entry - exit|) mod period`, the point
/// `delta / 2` past `entry`, on the line from `exit` (or on the boundary line when the two points coincide), so the
/// path `exit -> turn -> entry` is `delta` longer than the boundary piece. Pushes nothing when `delta` is zero, or
/// when it cannot be computed because the stroked length overflowed to infinity.
fn push_dash_turn(
    out: &mut Vec<[f64; 2]>,
    exit: [f64; 2],
    entry: [f64; 2],
    length: f64,
    period: f64,
    plane: HalfPlane,
) {
    let delta = (length - distance(exit, entry)).rem_euclid(period);
    // An infinite length (an overflow) gives NaN here; the turn is then left out.
    if delta.is_finite() && delta > 0.0 {
        push_point(
            out,
            along(
                entry,
                direction(exit, entry, plane.direction()),
                delta / 2.0,
            ),
        );
    }
}

/// Append `point` unless it equals the last point, so clipping adds no zero-length segment.
fn push_point(out: &mut Vec<[f64; 2]>, point: [f64; 2]) {
    if out.last() != Some(&point) {
        out.push(point);
    }
}

/// Return `point + length * direction`.
fn along(point: [f64; 2], direction: [f64; 2], length: f64) -> [f64; 2] {
    [
        point[0] + length * direction[0],
        point[1] + length * direction[1],
    ]
}

/// Return the unit vector from `from` to `to`, or `fallback` for two points that coincide.
///
/// Numeric domain: finite points of any magnitude up to `f64::MAX`; the result is finite. The difference is formed
/// from halved coordinates, which cannot overflow, and divided by its largest component before its length is taken,
/// so that length lies in `[1, sqrt(2)]`. Halving is exact for coordinates above 2^-1021.
fn direction(from: [f64; 2], to: [f64; 2], fallback: [f64; 2]) -> [f64; 2] {
    let half = [to[0] / 2.0 - from[0] / 2.0, to[1] / 2.0 - from[1] / 2.0];
    let largest = half[0].abs().max(half[1].abs());
    if largest == 0.0 {
        return fallback;
    }
    let scaled = [half[0] / largest, half[1] / largest];
    let length = scaled[0].hypot(scaled[1]);
    [scaled[0] / length, scaled[1] / length]
}

/// Return the Euclidean distance of two points.
fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

/// One side of a band: the points with `p[axis] >= bound` (`upper` false) or `p[axis] <= bound` (`upper` true).
#[derive(Clone, Copy, Debug)]
struct HalfPlane {
    /// Coordinate index: 0 for x, 1 for y.
    axis: usize,
    /// Coordinate of the boundary line.
    bound: f64,
    /// The half-plane lies below the bound.
    upper: bool,
}

impl HalfPlane {
    /// Return whether `p` lies in the half-plane, boundary included.
    fn inside(self, p: [f64; 2]) -> bool {
        if self.upper {
            p[self.axis] <= self.bound
        } else {
            p[self.axis] >= self.bound
        }
    }

    /// Return the point where the segment from `inner` (in the half-plane) to `outer` (outside it) crosses the
    /// boundary line: exactly the bound on the clipped axis, and on the other axis the coordinate of the segment
    /// there.
    ///
    /// Input: two finite points on either side of the boundary line, of any magnitude up to `f64::MAX`.
    /// Output: a finite point between the two endpoints. Numeric domain: for endpoints up to about 1e28 px, the
    /// point lies within 0.01 px of the exact segment (see the module documentation for the measured errors);
    /// beyond that, the point is still finite and lies on the boundary between the endpoints.
    ///
    /// Theory: the crossing is `n_o + (bound - n_a) (f_o - n_o) / (f_a - n_a)`, with `n` the endpoint nearer to the
    /// boundary line, `f` the other one, `a` the clipped axis, and `o` the other axis. In 64-bit floats, the terms
    /// have the size of the endpoints, and their sum cancels down to the size of the crossing: near 1e20, the
    /// rounding unit is 16384 px, so the line from (-1e20, -3e20) to (1e22, 3e22), which is y = 3x, would miss
    /// the canvas (catastrophic cancellation). No order of 64-bit operations avoids it, because the result needs
    /// more significant bits than one float holds. The function therefore computes in double-double arithmetic
    /// ([`DoubleDouble`], about 106 significant bits): the three differences are exact, and the product, the
    /// quotient, and the sum keep a relative error of about 2^-104 of their terms. The error of the crossing is then
    /// about `2^-104 |n|`, below 1e-11 px at 1e20. Coordinates above 2^500 are first scaled down by a power of two,
    /// which is exact, so that no product overflows. The result is clamped to the range of the two endpoints.
    fn crossing(self, inner: [f64; 2], outer: [f64; 2]) -> [f64; 2] {
        let (a, o) = (self.axis, 1 - self.axis);
        // Interpolate from the endpoint nearer to the boundary line.
        let (near, far) = if (outer[a] - self.bound).abs() < (inner[a] - self.bound).abs() {
            (outer, inner)
        } else {
            (inner, outer)
        };
        let largest = [near[0], near[1], far[0], far[1], self.bound]
            .iter()
            .fold(0.0_f64, |largest, value| largest.max(value.abs()));
        let scale = if largest > 2.0_f64.powi(500) {
            2.0_f64.powi(-524)
        } else {
            1.0
        };
        let [near_a, near_o, far_a, far_o, bound] =
            [near[a], near[o], far[a], far[o], self.bound].map(|value| value * scale);
        let offset = DoubleDouble::difference(bound, near_a)
            .mul(DoubleDouble::difference(far_o, near_o))
            .div(DoubleDouble::difference(far_a, near_a));
        let value = DoubleDouble::from(near_o).add(offset).value() / scale;
        let mut point = [0.0; 2];
        point[a] = self.bound;
        point[o] = if value.is_nan() {
            near[o]
        } else {
            value.clamp(near[o].min(far[o]), near[o].max(far[o]))
        };
        point
    }

    /// Return a unit vector along the boundary line.
    fn direction(self) -> [f64; 2] {
        if self.axis == 0 {
            [0.0, 1.0]
        } else {
            [1.0, 0.0]
        }
    }
}

/// A double-double number `hi + lo`, with `|lo|` at most half a rounding unit of `hi`: about 106 significant bits
/// from two 64-bit floats.
///
/// Behavior: the operations below keep a relative error of about 2^-104 (Dekker 1971; the double-double
/// algorithms of the QD library of Hida, Li, and Bailey). Inputs and results must stay below about 2^996 in
/// magnitude, so that no product overflows; [`HalfPlane::crossing`] scales its coordinates to meet this.
///
/// Theory: a sum or a product of two floats rounds once, and its rounding error is itself a float. The error-free
/// transformations [`two_sum`] and [`two_product`] return the rounded result and that error, so `hi + lo` keeps
/// the bits that one float drops.
#[derive(Clone, Copy, Debug)]
struct DoubleDouble {
    /// The rounded value.
    hi: f64,
    /// The rounding error of `hi`.
    lo: f64,
}

impl From<f64> for DoubleDouble {
    /// Return `value` as a double-double number with a zero low part.
    fn from(value: f64) -> Self {
        Self { hi: value, lo: 0.0 }
    }
}

impl DoubleDouble {
    /// Return `a - b` exactly.
    fn difference(a: f64, b: f64) -> Self {
        let (hi, lo) = two_sum(a, -b);
        Self { hi, lo }
    }

    /// Return the sum of two double-double numbers.
    fn add(self, other: Self) -> Self {
        let (sum, error) = two_sum(self.hi, other.hi);
        let (low, low_error) = two_sum(self.lo, other.lo);
        let (sum, error) = fast_two_sum(sum, error + low);
        let (hi, lo) = fast_two_sum(sum, error + low_error);
        Self { hi, lo }
    }

    /// Return the product of two double-double numbers.
    fn mul(self, other: Self) -> Self {
        let (product, error) = two_product(self.hi, other.hi);
        let (hi, lo) = fast_two_sum(product, error + (self.hi * other.lo + self.lo * other.hi));
        Self { hi, lo }
    }

    /// Return the quotient of two double-double numbers; `other` must not be zero.
    ///
    /// Behavior: long division with float digits. Each digit is the 64-bit quotient of the remainder so far, and
    /// three digits give the 106 bits.
    fn div(self, other: Self) -> Self {
        let remainder = |value: Self, digit: f64| value.add(other.mul(Self::from(-digit)));
        let first = self.hi / other.hi;
        let rest = remainder(self, first);
        let second = rest.hi / other.hi;
        let third = remainder(rest, second).hi / other.hi;
        let (hi, lo) = fast_two_sum(first, second);
        Self { hi, lo }.add(Self::from(third))
    }

    /// Return the value rounded to one 64-bit float.
    fn value(self) -> f64 {
        self.hi + self.lo
    }
}

/// Return `a + b` rounded and its exact rounding error (Knuth's two-sum, for any order of magnitudes).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_part = sum - a;
    (sum, (a - (sum - b_part)) + (b - b_part))
}

/// Return `a + b` rounded and its exact rounding error, for `|a| >= |b|` or `a = 0` (Dekker's fast two-sum).
fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    (sum, b - (sum - a))
}

/// Return `a * b` rounded and its exact rounding error (Dekker's two-product with Veltkamp's split).
///
/// The split writes each factor as the sum of two parts of at most 26 significant bits, whose products are exact.
/// It needs no fused multiply-add, so the result does not depend on the platform. Exact for `|a|` and `|b|` below
/// 2^996 when no partial product falls below the smallest normal float.
fn two_product(a: f64, b: f64) -> (f64, f64) {
    let split = |value: f64| {
        // 2^27 + 1: the product keeps the upper 26 bits of `value` in `high`.
        let scaled = 134_217_729.0 * value;
        let high = scaled - (scaled - value);
        (high, value - high)
    };
    let product = a * b;
    let ((a_high, a_low), (b_high, b_low)) = (split(a), split(b));
    let error = ((a_high * b_high - product) + a_high * b_low + a_low * b_high) + a_low * b_low;
    (product, error)
}

/// An axis-aligned rectangle `[x0, x1] x [y0, y1]` of user coordinates.
#[derive(Clone, Copy, Debug)]
struct Rect {
    /// Horizontal limits.
    x: [f64; 2],
    /// Vertical limits.
    y: [f64; 2],
}

impl Rect {
    /// Return whether `p` lies in the rectangle, boundary included; false for a nonfinite coordinate.
    fn contains(self, p: [f64; 2]) -> bool {
        p[0] >= self.x[0] && p[0] <= self.x[1] && p[1] >= self.y[0] && p[1] <= self.y[1]
    }

    /// Return whether `other` lies completely in the rectangle.
    fn contains_rect(self, other: Rect) -> bool {
        self.contains([other.x[0], other.y[0]]) && self.contains([other.x[1], other.y[1]])
    }

    /// Return whether the two rectangles share a point.
    fn intersects(self, other: Rect) -> bool {
        self.x[0] <= other.x[1]
            && other.x[0] <= self.x[1]
            && self.y[0] <= other.y[1]
            && other.y[0] <= self.y[1]
    }

    /// Return the common part of two intersecting rectangles.
    fn intersection(self, other: Rect) -> Rect {
        Rect {
            x: [self.x[0].max(other.x[0]), self.x[1].min(other.x[1])],
            y: [self.y[0].max(other.y[0]), self.y[1].min(other.y[1])],
        }
    }

    /// Return the rectangle widened by `margin` on every side.
    fn widened(self, margin: f64) -> Rect {
        Rect {
            x: [self.x[0] - margin, self.x[1] + margin],
            y: [self.y[0] - margin, self.y[1] + margin],
        }
    }

    /// Return the rectangle in coordinates whose origin lies at `origin`.
    fn shifted(self, origin: [f64; 2]) -> Rect {
        Rect {
            x: [self.x[0] - origin[0], self.x[1] - origin[0]],
            y: [self.y[0] - origin[1], self.y[1] - origin[1]],
        }
    }

    /// Return the Euclidean distance from `p` to the rectangle, zero inside; infinity for a nonfinite point.
    fn distance(self, p: [f64; 2]) -> f64 {
        let gap =
            |value: f64, limits: [f64; 2]| (limits[0] - value).max(value - limits[1]).max(0.0);
        let d = gap(p[0], self.x).hypot(gap(p[1], self.y));
        if d.is_nan() { f64::INFINITY } else { d }
    }

    /// Return the four half-planes whose intersection is the rectangle.
    fn planes(self) -> [HalfPlane; 4] {
        [
            HalfPlane {
                axis: 0,
                bound: self.x[0],
                upper: false,
            },
            HalfPlane {
                axis: 0,
                bound: self.x[1],
                upper: true,
            },
            HalfPlane {
                axis: 1,
                bound: self.y[0],
                upper: false,
            },
            HalfPlane {
                axis: 1,
                bound: self.y[1],
                upper: true,
            },
        ]
    }
}

/// The inner band (clipping) and the outer band (trigger) of a document.
#[derive(Clone, Copy, Debug)]
struct Bands {
    /// The canvas widened by `INNER_MARGIN` figure sizes.
    inner: Rect,
    /// The canvas widened by `OUTER_MARGIN` figure sizes.
    outer: Rect,
}

impl Bands {
    /// Return the bands of the root `<svg>` tag: its `viewBox`, or else `[0, width] x [0, height]`.
    fn of_root(tag: &Tag<'_>) -> Option<Bands> {
        let canvas = match tag.attribute("viewBox").map(point_list_numbers) {
            Some(Some(values)) if values.len() == 4 => Rect {
                x: [values[0], values[0] + values[2]],
                y: [values[1], values[1] + values[3]],
            },
            _ => Rect {
                x: [0.0, plain_number(tag.attribute("width")?)?],
                y: [0.0, plain_number(tag.attribute("height")?)?],
            },
        };
        let size = (canvas.x[1] - canvas.x[0]).max(canvas.y[1] - canvas.y[0]);
        (size.is_finite() && size > 0.0).then(|| Bands {
            inner: canvas.widened(INNER_MARGIN * size),
            outer: canvas.widened(OUTER_MARGIN * size),
        })
    }

    /// Return the bands in the coordinates of a viewport whose origin lies at `origin` of the root.
    fn shifted(self, origin: [f64; 2]) -> Bands {
        Bands {
            inner: self.inner.shifted(origin),
            outer: self.outer.shifted(origin),
        }
    }
}

/// The inherited presentation of an element: what it draws and where its coordinates lie.
#[derive(Clone, Copy, Debug)]
struct Style {
    /// The fill is not `none`; the SVG default fill is black.
    filled: bool,
    /// The stroke is not `none`; the SVG default stroke is `none`.
    stroked: bool,
    /// Period of the dash pattern; `None` for a solid stroke.
    period: Option<f64>,
    /// Font size in user units; the SVG default is 16.
    font_size: f64,
    /// Origin of the current viewport in root coordinates.
    origin: [f64; 2],
    /// The coordinates are not in a known frame, or the dash pattern is unknown: copy the elements unchanged.
    foreign: bool,
}

impl Style {
    /// The initial style of the root viewport.
    const ROOT: Style = Style {
        filled: true,
        stroked: false,
        period: None,
        font_size: 16.0,
        origin: [0.0, 0.0],
        foreign: false,
    };

    /// Return the style of an element with the presentation attributes of `tag` and this inherited style.
    fn with(self, tag: &Tag<'_>) -> Style {
        let mut style = self;
        if let Some(fill) = tag.attribute("fill") {
            style.filled = fill.trim() != "none";
        }
        if let Some(stroke) = tag.attribute("stroke") {
            style.stroked = stroke.trim() != "none";
        }
        if let Some(dashes) = tag.attribute("stroke-dasharray") {
            match dash_period(dashes) {
                Some(period) => style.period = period,
                None => style.foreign = true,
            }
        }
        if let Some(size) = tag.attribute("font-size") {
            let size = size.trim();
            if let Some(percent) = size.strip_suffix('%').and_then(plain_number) {
                style.font_size *= percent / 100.0;
            } else if let Some(value) = plain_number(size) {
                style.font_size = value;
            }
        }
        // A text reads its own transform (see `text_anchor`); a transform of any other element changes the frame.
        if tag.name != "text" && tag.attribute("transform").is_some() {
            style.foreign = true;
        }
        style
    }

    /// Return the style of a nested `<svg>`: its `x` and `y` move the origin when its view box maps one to one.
    fn nested_viewport(self, tag: &Tag<'_>) -> Style {
        let mut style = self;
        let offset = [tag.attribute("x"), tag.attribute("y")]
            .map(|value| value.map_or(Some(0.0), plain_number));
        let view = tag.attribute("viewBox").map(point_list_numbers);
        let size = [tag.attribute("width"), tag.attribute("height")]
            .map(|value| value.and_then(plain_number));
        let view_origin = match view {
            None => Some([0.0, 0.0]),
            Some(Some(values))
                if values.len() == 4 && size == [Some(values[2]), Some(values[3])] =>
            {
                Some([values[0], values[1]])
            }
            _ => None,
        };
        match (offset, view_origin) {
            ([Some(x), Some(y)], Some(view_origin)) => {
                style.origin = [
                    style.origin[0] + x - view_origin[0],
                    style.origin[1] + y - view_origin[1],
                ];
            }
            _ => style.foreign = true,
        }
        style
    }
}

/// Return the dash period of a `stroke-dasharray` value: `Some(None)` for a solid stroke (`none`, all zeros, or a
/// negative value, which renderers draw solid), `Some(Some(period))` for a dash pattern, and `None` for a value
/// with units. The period is the sum of the values, doubled for an odd count (the list repeats).
fn dash_period(value: &str) -> Option<Option<f64>> {
    let value = value.trim();
    if value == "none" {
        return Some(None);
    }
    let values = point_list_numbers(value)?;
    let sum: f64 = values.iter().sum();
    // The numbers are finite, so the sum is finite or infinite, never NaN.
    if values.iter().any(|v| *v < 0.0) || !sum.is_finite() || sum <= 0.0 {
        return Some(None);
    }
    Some(Some(if values.len() % 2 == 1 {
        2.0 * sum
    } else {
        sum
    }))
}

/// Return the anchor of a text element in the coordinates of its parent: its first `x` and `y` values, moved by
/// its `transform`. Returns `None` for values with units or a transform other than `translate` and `rotate`.
fn text_anchor(tag: &Tag<'_>) -> Option<[f64; 2]> {
    let first = |name: &str| match tag.attribute(name) {
        Some(values) => point_list_numbers(values)?.first().copied().or(Some(0.0)),
        None => Some(0.0),
    };
    let mut anchor = [first("x")?, first("y")?];
    let Some(transform) = tag.attribute("transform") else {
        return Some(anchor);
    };
    // A transform list applies from right to left to a point.
    let mut functions = Vec::new();
    for item in transform
        .split(')')
        .map(str::trim)
        .filter(|item| !item.is_empty())
    {
        let (name, arguments) = item.split_once('(')?;
        functions.push((
            name.trim().trim_start_matches(',').trim(),
            point_list_numbers(arguments)?,
        ));
    }
    for (name, arguments) in functions.iter().rev() {
        anchor = match (*name, arguments.as_slice()) {
            ("translate", [x]) => [anchor[0] + x, anchor[1]],
            ("translate", [x, y]) => [anchor[0] + x, anchor[1] + y],
            ("rotate", [angle]) => rotated(anchor, *angle, [0.0, 0.0]),
            ("rotate", [angle, x, y]) => rotated(anchor, *angle, [*x, *y]),
            _ => return None,
        };
    }
    Some(anchor)
}

/// Return `point` rotated by `degrees` (clockwise on the screen, as in SVG) about `center`.
fn rotated(point: [f64; 2], degrees: f64, center: [f64; 2]) -> [f64; 2] {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let (x, y) = (point[0] - center[0], point[1] - center[1]);
    [center[0] + x * cos - y * sin, center[1] + x * sin + y * cos]
}

/// Return the number of characters of the text content of an element, without its markup.
fn text_content_length(content: &str) -> usize {
    let mut count = 0;
    let mut in_tag = false;
    for character in content.chars() {
        match character {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => count += 1,
            _ => {}
        }
    }
    count
}

/// One subpath of path data: absolute points and whether `Z` closes it.
#[derive(Clone, Debug)]
struct Subpath {
    /// Absolute points in drawing order; the first one is the start of the subpath.
    points: Vec<[f64; 2]>,
    /// The subpath ends with a closing segment back to its start.
    closed: bool,
}

/// One absolute step of path data.
#[derive(Clone, Copy, Debug)]
enum Step {
    /// Start a subpath at the point.
    Move([f64; 2]),
    /// Draw a straight segment to the point.
    Line([f64; 2]),
    /// Close the subpath.
    Close,
}

/// Call `visit` for each step of the path data `d`, with absolute points.
///
/// Input: path data with the commands M, L, H, V, and Z in either case, numbers separated by white space or
/// commas, and implicit command repetition. Output: `Some(())`, or `None` for another command or malformed data.
fn walk_path(d: &str, mut visit: impl FnMut(Step)) -> Option<()> {
    let mut scanner = Scanner {
        bytes: d.as_bytes(),
        position: 0,
    };
    let (mut current, mut start) = ([0.0, 0.0], [0.0, 0.0]);
    let mut command: Option<u8> = None;
    loop {
        scanner.skip_separators();
        let Some(&byte) = scanner.bytes.get(scanner.position) else {
            return Some(());
        };
        let letter = if byte.is_ascii_alphabetic() {
            scanner.position += 1;
            byte
        } else {
            command?
        };
        let relative = letter.is_ascii_lowercase();
        let offset = if relative { current } else { [0.0, 0.0] };
        match letter.to_ascii_uppercase() {
            b'M' => {
                let point = [offset[0] + scanner.number()?, offset[1] + scanner.number()?];
                visit(Step::Move(point));
                (current, start) = (point, point);
                command = Some(if relative { b'l' } else { b'L' });
            }
            b'L' => {
                current = [offset[0] + scanner.number()?, offset[1] + scanner.number()?];
                visit(Step::Line(current));
                command = Some(letter);
            }
            b'H' => {
                current = [offset[0] + scanner.number()?, current[1]];
                visit(Step::Line(current));
                command = Some(letter);
            }
            b'V' => {
                current = [current[0], offset[1] + scanner.number()?];
                visit(Step::Line(current));
                command = Some(letter);
            }
            b'Z' => {
                visit(Step::Close);
                current = start;
                command = None;
            }
            _ => return None,
        }
    }
}

/// Return the subpaths of path data, or `None` for data that [`walk_path`] rejects or that draws before a move.
fn subpaths(d: &str) -> Option<Vec<Subpath>> {
    let mut list: Vec<Subpath> = Vec::new();
    let mut valid = true;
    walk_path(d, |step| match step {
        Step::Move(point) => list.push(Subpath {
            points: vec![point],
            closed: false,
        }),
        Step::Line(point) => match list.last_mut() {
            // A segment after `Z` starts a new subpath at the start of the closed one.
            Some(last) if last.closed => {
                let start = last.points[0];
                list.push(Subpath {
                    points: vec![start, point],
                    closed: false,
                });
            }
            Some(last) => last.points.push(point),
            None => valid = false,
        },
        Step::Close => match list.last_mut() {
            Some(last) => last.closed = true,
            None => valid = false,
        },
    })?;
    valid.then_some(list)
}

/// Return path data of absolute `M`, `L`, and `Z` commands for the subpaths.
fn path_data(subpaths: &[Subpath]) -> String {
    let mut d = String::new();
    for subpath in subpaths {
        for (index, point) in subpath.points.iter().enumerate() {
            d.push(if index == 0 { 'M' } else { 'L' });
            d.push_str(&format_number(point[0]));
            d.push(',');
            d.push_str(&format_number(point[1]));
        }
        if subpath.closed {
            d.push('Z');
        }
    }
    d
}

/// Return `value` with at most three decimals and without trailing zeros, for example `-12.5` or `3`.
fn format_number(value: f64) -> String {
    let mut text = format!("{value:.3}");
    if text.contains('.') {
        let kept = text.trim_end_matches('0').trim_end_matches('.').len();
        text.truncate(kept);
    }
    if text == "-0" { "0".into() } else { text }
}

/// Return the number of an attribute value without units, such as `640` or `12.5`; `None` otherwise.
fn plain_number(value: &str) -> Option<f64> {
    let value = value.trim();
    let value = value.strip_suffix("px").unwrap_or(value);
    value.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Return the numbers of a list separated by white space or commas, such as `0 0 640 480`; `None` for another token.
fn point_list_numbers(value: &str) -> Option<Vec<f64>> {
    let mut scanner = Scanner {
        bytes: value.as_bytes(),
        position: 0,
    };
    let mut numbers = Vec::new();
    loop {
        scanner.skip_separators();
        if scanner.position == scanner.bytes.len() {
            return Some(numbers);
        }
        numbers.push(scanner.number()?);
    }
}

/// Return the points of a `points` attribute, `None` for an odd count or another token.
fn point_list(value: &str) -> Option<Vec<[f64; 2]>> {
    let numbers = point_list_numbers(value)?;
    (numbers.len() % 2 == 0 && !numbers.is_empty())
        .then(|| numbers.chunks(2).map(|p| [p[0], p[1]]).collect())
}

/// A reader of SVG numbers in path data and number lists.
struct Scanner<'a> {
    /// The text.
    bytes: &'a [u8],
    /// Index of the next unread byte.
    position: usize,
}

impl Scanner<'_> {
    /// Skip white space and commas.
    fn skip_separators(&mut self) {
        while self
            .bytes
            .get(self.position)
            .is_some_and(|b| b.is_ascii_whitespace() || *b == b',')
        {
            self.position += 1;
        }
    }

    /// Read one finite number: an optional sign, digits with an optional fraction, and an optional exponent.
    /// Return `None` when no number starts at the position.
    ///
    /// A number without an exponent and with at most 15 digits, the form of this crate, is the quotient of its
    /// digits as an integer and a power of ten. Both are exact in `f64`, and a division rounds correctly, so the
    /// value equals the one of `str::parse`, which reads every other number.
    fn number(&mut self) -> Option<f64> {
        /// The powers of ten that `f64` holds exactly, up to the 15 digits of the short form.
        const POWERS: [f64; 16] = [
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
        ];
        self.skip_separators();
        let start = self.position;
        let negative = self.bytes.get(self.position) == Some(&b'-');
        if matches!(self.bytes.get(self.position), Some(b'+' | b'-')) {
            self.position += 1;
        }
        let (mut mantissa, mut count, mut fraction) = (0u64, 0usize, 0usize);
        let mut digits = |scanner: &mut Self, after_point: bool| {
            while let Some(digit) = scanner
                .bytes
                .get(scanner.position)
                .filter(|b| b.is_ascii_digit())
            {
                if count < 19 {
                    mantissa = mantissa * 10 + u64::from(digit - b'0');
                }
                count += 1;
                fraction += usize::from(after_point);
                scanner.position += 1;
            }
        };
        digits(self, false);
        if self.bytes.get(self.position) == Some(&b'.') {
            self.position += 1;
            digits(self, true);
        }
        if count == 0 {
            self.position = start;
            return None;
        }
        let mut exponent = false;
        if matches!(self.bytes.get(self.position), Some(b'e' | b'E')) {
            let mark = self.position;
            self.position += 1;
            if matches!(self.bytes.get(self.position), Some(b'+' | b'-')) {
                self.position += 1;
            }
            let first = self.position;
            while self
                .bytes
                .get(self.position)
                .is_some_and(u8::is_ascii_digit)
            {
                self.position += 1;
            }
            exponent = self.position > first;
            if !exponent {
                self.position = mark;
            }
        }
        if !exponent && count <= 15 {
            let magnitude = mantissa as f64 / POWERS[fraction];
            return Some(if negative { -magnitude } else { magnitude });
        }
        std::str::from_utf8(&self.bytes[start..self.position])
            .ok()?
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
    }
}

/// One start tag: its name, its attribute text, and where it ends.
struct Tag<'a> {
    /// Element name, such as `path`.
    name: &'a str,
    /// Text between the name and the closing `>` or `/>`.
    body: &'a str,
    /// Index after the closing `>`.
    end: usize,
    /// The tag ends with `/>` and has no children.
    self_closing: bool,
}

impl<'a> Tag<'a> {
    /// Read the start tag at `start`, the index of its `<`. Return `None` for a tag without a name or an end.
    fn read(svg: &'a str, start: usize) -> Option<Tag<'a>> {
        let bytes = svg.as_bytes();
        let name_end = (start + 1..bytes.len()).find(|&i| {
            !(bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b':' | b'-' | b'_'))
        })?;
        let mut quote: Option<u8> = None;
        let mut close = name_end;
        loop {
            let byte = *bytes.get(close)?;
            match quote {
                Some(q) if byte == q => quote = None,
                Some(_) => {}
                None if byte == b'"' || byte == b'\'' => quote = Some(byte),
                None if byte == b'>' => break,
                None => {}
            }
            close += 1;
        }
        let self_closing = bytes[close - 1] == b'/';
        let body_end = if self_closing { close - 1 } else { close };
        Some(Tag {
            name: &svg[start + 1..name_end],
            body: &svg[name_end..body_end],
            end: close + 1,
            self_closing,
        })
    }

    /// Return the value of the attribute `name`, if present.
    fn attribute(&self, name: &str) -> Option<&'a str> {
        Attributes { rest: self.body }
            .find(|(key, _, _)| *key == name)
            .map(|(_, value, _)| value)
    }

    /// Return the index after the element: after this tag when it closes itself, else after its end tag.
    /// The elements that the pass reads or skips do not hold an element of their own name.
    fn element_end(&self, svg: &str) -> Option<usize> {
        if self.self_closing {
            return Some(self.end);
        }
        let close = format!("</{}", self.name);
        let found = self.end + svg[self.end..].find(&close)?;
        Some(found + svg[found..].find('>')? + 1)
    }
}

/// The attributes of a start tag in document order: name, raw value, and quote character.
struct Attributes<'a> {
    /// The unread attribute text.
    rest: &'a str,
}

impl<'a> Iterator for Attributes<'a> {
    type Item = (&'a str, &'a str, char);

    /// Return the next attribute, or `None` at the end of the tag or at malformed text.
    fn next(&mut self) -> Option<Self::Item> {
        let rest = self.rest.trim_start();
        let equals = rest.find('=')?;
        let name = rest[..equals].trim();
        let after = rest[equals + 1..].trim_start();
        let quote = after.chars().next().filter(|c| *c == '"' || *c == '\'')?;
        let value_end = after[1..].find(quote)? + 1;
        self.rest = &after[value_end + 1..];
        Some((name, &after[1..value_end], quote))
    }
}

/// Return a start tag named `name` with the attributes of `body`: values in `replaced` take the place of the old
/// values (or are appended when absent), and names in `removed` are left out.
fn start_tag(
    name: &str,
    body: &str,
    replaced: &[(&str, &str)],
    removed: &[&str],
    self_closing: bool,
) -> String {
    let mut tag = format!("<{name}");
    let mut written: Vec<&str> = Vec::new();
    for (key, value, quote) in (Attributes { rest: body }) {
        if removed.contains(&key) && !replaced.iter().any(|(k, _)| *k == key) {
            continue;
        }
        let value = replaced
            .iter()
            .find(|(k, _)| *k == key)
            .map_or(value, |(_, v)| *v);
        write!(tag, " {key}={quote}{value}{quote}").unwrap();
        written.push(key);
    }
    for (key, value) in replaced {
        if !written.contains(key) {
            write!(tag, " {key}=\"{value}\"").unwrap();
        }
    }
    tag.push_str(if self_closing { "/>" } else { ">" });
    tag
}
