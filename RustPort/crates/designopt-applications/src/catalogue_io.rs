//! Explicit bounded loading of caller-owned quadrotor catalogue facet tables.
//!
//! A catalogue folder holds one comma-separated value (CSV) file per component.
//! Each file has one header row and one row per convex-hull facet.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use designopt_io::csv::{CsvOptions, read_csv};
use ndarray::Array2;

use crate::{CatalogueHull, QuadrotorCatalogues, QuadrotorComponent};

/// Explicit loading evidence for one component file. Counts do not prove catalogue provenance or validity.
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

/// Loaded immutable catalogue boundaries and per-file evidence. The loader never supplies default catalogue data.
#[derive(Debug, Clone)]
pub struct LoadedQuadrotorCatalogues {
    /// Validated `3,2,2,3,3`-dimensional boundaries ready for model evaluation.
    pub catalogues: QuadrotorCatalogues,
    /// One file record per component, in documented component order.
    pub files: Vec<ComponentCatalogueLoadDiagnostics>,
    /// Total elapsed file loading and boundary validation time, in seconds.
    pub elapsed_seconds: f64,
}

/// Return the exact header of one component facet file.
///
/// The header holds `point_<name>` for each property of `QuadrotorComponent::property_names`,
/// then `normal_<name>` for each property, in that order.
pub fn catalogue_csv_header(component: QuadrotorComponent) -> Vec<String> {
    let names = component.property_names();
    names
        .iter()
        .map(|name| format!("point_{name}"))
        .chain(names.iter().map(|name| format!("normal_{name}")))
        .collect()
}

/// Build one component boundary from CSV records that the caller has already read.
///
/// `records[0]` must equal `catalogue_csv_header(component)` exactly: same names, same order, and same case.
/// Every later record is one facet. Its first half holds the facet reference point, and its second half holds
/// the inward normal, both in the component units. At least one facet is required.
/// Each value must be a finite decimal number. The parser is correctly rounded, so the shortest round-trip
/// decimal text of a binary64 value gives that value exactly. Blank cells, NaN, and infinity are errors.
/// `CatalogueHull::from_facets` then rejects zero normals. Normals are not rescaled.
/// Errors name the component, the record number (the header is record 1), and the column.
pub fn catalogue_hull_from_csv_records(
    component: QuadrotorComponent,
    records: &[Vec<String>],
) -> Result<CatalogueHull> {
    let header = catalogue_csv_header(component);
    let Some((first, facets)) = records.split_first() else {
        return Err(DesignOptError::InvalidInput(format!(
            "{} has no header row",
            component.catalogue_filename()
        )));
    };
    if *first != header {
        return Err(DesignOptError::InvalidInput(format!(
            "{} header must be {:?}, found {first:?}",
            component.catalogue_filename(),
            header.join(",")
        )));
    }
    if facets.is_empty() {
        return Err(DesignOptError::InvalidInput(format!(
            "{} has a header but no facet rows",
            component.catalogue_filename()
        )));
    }
    let dimension = component.dimension();
    let mut points = Array2::zeros((facets.len(), dimension));
    let mut normals = Array2::zeros((facets.len(), dimension));
    for (row, record) in facets.iter().enumerate() {
        if record.len() != header.len() {
            return Err(DesignOptError::InvalidInput(format!(
                "{} record {} has {} fields, expected {}",
                component.catalogue_filename(),
                row + 2,
                record.len(),
                header.len()
            )));
        }
        for (column, field) in record.iter().enumerate() {
            let value = field
                .parse::<f64>()
                .ok()
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    DesignOptError::InvalidInput(format!(
                        "{} record {} column {} must be a finite number, found {field:?}",
                        component.catalogue_filename(),
                        row + 2,
                        header[column]
                    ))
                })?;
            if column < dimension {
                points[[row, column]] = value;
            } else {
                normals[[row, column - dimension]] = value;
            }
        }
    }
    CatalogueHull::from_facets(points, normals)
}

/// Read the five component facet files from one caller-owned folder.
///
/// The folder must contain `QuadrotorComponent::catalogue_filename` for every component.
/// `limits` bounds the encoded bytes, records, fields, and field length of each file.
/// Use the default comma delimiter. Line endings can be LF or CRLF.
/// Files are read only on this explicit call. Existing catalogue objects never refresh from disk implicitly.
/// No bundled snapshot, default folder, or other runtime is used.
/// File-system failures return `DesignOptError::Io`. Malformed content returns `DesignOptError::InvalidInput`.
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
        let records = read_csv(bytes.as_slice(), limits)?;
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
