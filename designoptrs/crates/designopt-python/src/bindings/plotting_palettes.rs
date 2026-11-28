//! Bind the color-blind accessible palettes: IBM, Okabe-Ito, and the 18 Paul Tol palettes.
//!
//! Each function returns the selected colors as a float64 array of shape `(n, 3)`: the native
//! byte channels divided by 255, so every channel lies in [0, 1]. A request is a zero-based index
//! or a color name in any letter case. `None` selects the whole palette in palette order.

use super::native_error;
use super::scalars::checked_extract;
use designopt_plotting::palettes::{
    ColorChoice, TolPalette, color_palette_ibm, color_palette_okabe_ito, color_palette_tol,
};
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyString};

/// One copied color request: a zero-based index or a color name.
enum Request {
    /// A zero-based index; the Tol palettes wrap it cyclically.
    Index(i64),
    /// A color name, matched without regard to ASCII letter case.
    Name(String),
}

/// Read one request: a string is a name, and an integer (a Python `int` or a NumPy integer
/// scalar) is an index. A Boolean is rejected before integer extraction, because Python reads
/// `True` as the integer 1, and a flag passed by mistake would then select a color.
fn request(value: &Bound<'_, PyAny>) -> PyResult<Request> {
    if let Ok(name) = value.cast::<PyString>() {
        return Ok(Request::Name(name.to_str()?.to_string()));
    }
    if value.is_instance_of::<PyBool>() {
        return Err(invalid_request());
    }
    checked_extract::<i64>(value)
        .map(Request::Index)
        .map_err(|_| invalid_request())
}

/// The error of a request that is neither an integer index nor a color name.
fn invalid_request() -> PyErr {
    PyValueError::new_err("palette indices must be valid zero-based integers or names")
}

/// Read the `index` argument: None (whole palette), one request, or a sequence of requests in
/// output order (an empty sequence selects no color).
fn requests(index: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<Request>>> {
    let Some(index) = index else {
        return Ok(None);
    };
    if index.is_instance_of::<PyString>() || index.is_instance_of::<PyBool>() {
        return Ok(Some(vec![request(index)?]));
    }
    if let Ok(single) = checked_extract::<i64>(index) {
        return Ok(Some(vec![Request::Index(single)]));
    }
    let items = index.try_iter().map_err(|_| invalid_request())?;
    Ok(Some(
        items
            .map(|item| item.and_then(|value| request(&value)))
            .collect::<PyResult<_>>()?,
    ))
}

/// Run one native palette selection on the copied requests and return the rows divided by 255.
fn select<'py>(
    py: Python<'py>,
    index: Option<&Bound<'py, PyAny>>,
    native: impl FnOnce(Option<&[ColorChoice<'_>]>) -> designopt_core::Result<Vec<[u8; 3]>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let copied = requests(index)?;
    let choices: Option<Vec<ColorChoice<'_>>> = copied.as_ref().map(|items| {
        items
            .iter()
            .map(|item| match item {
                Request::Index(index) => ColorChoice::Index(*index),
                Request::Name(name) => ColorChoice::Name(name),
            })
            .collect()
    });
    let rows = native(choices.as_deref()).map_err(native_error)?;
    let values = ndarray::Array2::from_shape_fn((rows.len(), 3), |(row, channel)| {
        f64::from(rows[row][channel]) / 255.0
    });
    Ok(values.into_pyarray(py))
}

/// Return IBM palette colors as rows of red, green, and blue in [0, 1].
///
/// Input: None for the five colors in palette order (blue, purple, pink, orange, yellow), or an
/// index `0 <= i < 5`, a color name, or a sequence of both. Output: shape `(n, 3)` in request
/// order. Errors (`ValueError`): an index outside the palette, an unknown name, and a Boolean or
/// another value that is not an integer or a name.
#[pyfunction(name = "color_palette_ibm", signature = (index=None))]
fn py_color_palette_ibm<'py>(
    py: Python<'py>,
    index: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    select(py, index, color_palette_ibm)
}

/// Return Okabe-Ito palette colors as rows of red, green, and blue in [0, 1].
///
/// Input: None for the eight colors in palette order (black, orange, sky-blue, bluish-green,
/// yellow, blue, vermilion, reddish-purple), or an index `0 <= i < 8`, a color name, or a sequence
/// of both. Output and errors: as for `color_palette_ibm`.
#[pyfunction(name = "color_palette_okabe_ito", signature = (index=None))]
fn py_color_palette_okabe_ito<'py>(
    py: Python<'py>,
    index: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    select(py, index, color_palette_okabe_ito)
}

/// Return Paul Tol palette colors as rows of red, green, and blue in [0, 1].
///
/// Inputs: `index` as for `color_palette_ibm`, except that an index of any sign wraps cyclically
/// (`-1` is the last color), and `palette_type`, one of the 18 palette names such as
/// `"bright"` (default), `"high-contrast"`, or `"discrete-rainbow-23"`, matched under
/// the choice-name rule of `designopt_core::choice_names`. Names select colors only
/// on the eight qualitative palettes. Errors (`ValueError`): an unknown palette name, an unknown
/// color name, a name on a palette without color names, and a Boolean or another invalid request.
#[pyfunction(name = "color_palette_tol", signature = (index=None, palette_type="bright"))]
fn py_color_palette_tol<'py>(
    py: Python<'py>,
    index: Option<&Bound<'py, PyAny>>,
    palette_type: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let palette = TolPalette::from_name(palette_type).ok_or_else(|| {
        let names: Vec<&str> = TolPalette::ALL.iter().map(|p| p.as_str()).collect();
        PyValueError::new_err(format!(
            "unknown Tol palette {palette_type:?}; use one of: {}",
            names.join(", ")
        ))
    })?;
    select(py, index, |choices| color_palette_tol(choices, palette))
}

/// Register the palette functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_color_palette_ibm, module)?)?;
    module.add_function(wrap_pyfunction!(py_color_palette_okabe_ito, module)?)?;
    module.add_function(wrap_pyfunction!(py_color_palette_tol, module)?)?;
    Ok(())
}
