//! Protect the continuation of results-workbook rows on new sheets.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::results_workbook_data;
use crate::{
    DesignVariable, JobControl, QuantityOfInterest, XRayConfig, XRayDomain, XRaySampleData,
    compute_stored_projections,
};
use designopt_io::workbook::CellValue;
use ndarray::array;

/// With two data rows per sheet, a stored panel of five rows gives the sheets `Results`, `Results 2`, `Results 3`,
/// and `Columns`. Each results sheet starts with the same header row, and the data rows keep their order: 2, 2,
/// and 1 rows. Fixture: two variables on [0, 1] and five stored rows inside the design space.
/// Regression: rows beyond the grid limit of one sheet are dropped, or a continuation sheet has no header.
#[test]
fn rows_continue_on_new_sheets() {
    let variables = ["x", "y"]
        .into_iter()
        .map(|name| DesignVariable::new(name, 0.0, 1.0, 0.0, 1.0).unwrap())
        .collect();
    let config = XRayConfig::new(
        variables,
        vec![QuantityOfInterest::new("q", f64::NEG_INFINITY, 1.0).unwrap()],
        "unused-model",
    )
    .unwrap();
    let data = XRaySampleData::new(
        array![[0.1, 0.1], [0.2, 0.2], [0.3, 0.3], [0.4, 0.4], [0.5, 0.5]].view(),
        array![[0.0], [0.5], [2.0], [0.5], [0.0]].view(),
        None,
        vec![],
        vec![],
    )
    .unwrap();
    let domain = XRayDomain::from_samples(config, data).unwrap();
    let result = compute_stored_projections(&domain, 0, &JobControl::new(30.0).unwrap()).unwrap();
    let workbook = results_workbook_data(domain.config(), &result, 2).unwrap();
    let names: Vec<&str> = workbook
        .sheets
        .iter()
        .map(|sheet| sheet.name.as_str())
        .collect();
    assert_eq!(names, ["Results", "Results 2", "Results 3", "Columns"]);
    let header = &workbook.sheets[0].rows[0];
    let mut designs = Vec::new();
    for (sheet, rows) in workbook.sheets[..3].iter().zip([2, 2, 1]) {
        assert_eq!(&sheet.rows[0], header, "{}", sheet.name);
        assert_eq!(sheet.rows.len(), rows + 1, "{}", sheet.name);
        designs.extend(sheet.rows[1..].iter().map(|row| row[3].clone()));
    }
    assert_eq!(
        designs,
        [0.1, 0.2, 0.3, 0.4, 0.5].map(CellValue::Number).to_vec()
    );
}
