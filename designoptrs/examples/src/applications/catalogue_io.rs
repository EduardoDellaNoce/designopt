//! Bounded loading of quadrotor catalogue facet files from a caller folder.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use designopt_io::csv::{CsvOptions, read_csv};

use crate::applications::{
    CatalogueHull, QuadrotorCatalogues, QuadrotorComponent, catalogue_hull_from_csv_records,
};

/// Loading diagnostics of one component file. The counts do not prove catalogue provenance or validity.
#[derive(Debug, Clone)]
pub struct ComponentCatalogueLoadDiagnostics {
    /// Component whose facet file was read.
    pub component: QuadrotorComponent,
    /// Encoded length of the file in bytes.
    pub input_bytes: usize,
    /// Number of facet rows after the header row.
    pub facets: usize,
    /// Wall-clock time to read, parse, and validate this file, in seconds.
    pub elapsed_seconds: f64,
}

/// Catalogue boundaries loaded from a caller folder, with per-file diagnostics.
///
/// The bundled catalogue of [`bundled_quadrotor_catalogues`](super::bundled_quadrotor_catalogues) needs no
/// loading.
#[derive(Debug, Clone)]
pub struct LoadedQuadrotorCatalogues {
    /// Validated `3,2,2,3,3`-dimensional boundaries ready for model evaluation.
    pub catalogues: QuadrotorCatalogues,
    /// One file record per component, in [`QuadrotorComponent::all`] order.
    pub files: Vec<ComponentCatalogueLoadDiagnostics>,
    /// Total elapsed file loading and boundary validation time, in seconds.
    pub elapsed_seconds: f64,
}

/// Read the five component facet files from one caller folder.
///
/// The folder holds one comma-separated value (CSV) file per component, named by
/// [`QuadrotorComponent::catalogue_filename`]. Each file has one header row and one row per convex-hull facet
/// ([`catalogue_hull_from_csv_records`]). `limits` bounds the encoded bytes, records, fields, and field length
/// of each file; keep the comma delimiter. Line endings can be LF or CRLF.
/// Files are read only on this call; a returned catalogue never refreshes from disk.
/// The call uses no default folder and does not fall back to the bundled catalogue. A folder that holds the
/// five bundled files gives the same boundaries as
/// [`bundled_quadrotor_catalogues`](super::bundled_quadrotor_catalogues).
///
/// # Errors
///
/// The errors of `CsvOptions::validate` for `limits`. `Io` when a file cannot be opened or read.
/// `InvalidInput` for a file larger than `limits.max_bytes` and for malformed content, with the errors of
/// `read_csv` and [`catalogue_hull_from_csv_records`].
pub fn load_quadrotor_catalogues(
    folder: impl AsRef<Path>,
    limits: &CsvOptions,
) -> Result<LoadedQuadrotorCatalogues> {
    limits.validate()?;
    let started = Instant::now();
    let mut hulls = Vec::with_capacity(5);
    let mut files = Vec::with_capacity(5);
    for component in QuadrotorComponent::all() {
        let file_started = Instant::now();
        let path = folder.as_ref().join(component.catalogue_filename());
        let bytes = read_bounded_file(&path, limits.max_bytes)?;
        let records = read_csv(bytes.as_slice(), limits, true)?;
        let hull = catalogue_hull_from_csv_records(component, &records)?;
        files.push(ComponentCatalogueLoadDiagnostics {
            component,
            input_bytes: bytes.len(),
            facets: records.len() - 1,
            elapsed_seconds: file_started.elapsed().as_secs_f64(),
        });
        hulls.push(hull);
    }
    let [motor, frame, esc, battery, propeller]: [CatalogueHull; 5] =
        hulls.try_into().map_err(|_| {
            DesignOptError::Evaluation(
                "internal catalogue sequence did not contain five components".into(),
            )
        })?;
    Ok(LoadedQuadrotorCatalogues {
        catalogues: QuadrotorCatalogues::new(motor, frame, esc, battery, propeller)?,
        files,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Read one whole file and fail when it holds more than `max_bytes` bytes.
fn read_bounded_file(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let io_error = |error: std::io::Error| {
        DesignOptError::Io(format!("read catalogue file {}: {error}", path.display()))
    };
    let file = File::open(path).map_err(io_error)?;
    let mut bytes = Vec::new();
    file.take(max_bytes as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() > max_bytes {
        return Err(DesignOptError::InvalidInput(format!(
            "catalogue file {} exceeds {max_bytes} bytes",
            path.display()
        )));
    }
    Ok(bytes)
}
