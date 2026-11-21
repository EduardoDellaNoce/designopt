//! Protects the witness rows of the planar witness redundancy rule (`witness_source`) and the reference
//! results of `prune_planar_cuts_by_witness`.
//!
//! The vectors `G023-witness-pruning.json` and `G025-witness-source.json` come from DesignOptPy. Kept cut
//! indices, kept anchors, and probe labels compare exactly. Witness coordinates and sampling boxes compare with
//! absolute tolerance `1e-12`: the sampling boxes after a linear-program bound differ from the exact box by about
//! `2.2e-15` in both libraries, by different rules.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, Array2};
use serde_json::Value;
use std::path::Path;

/// Absolute tolerance of witness coordinates and sampling-box bounds.
const TOLERANCE: f64 = 1e-12;

/// Read one reference vector of this crate.
///
/// Input: the file name in `tests/data/reference-vectors`. Output: the parsed JSON value.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Convert a JSON array of numbers to an owned vector.
fn floats(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_f64().unwrap())
        .collect()
}

/// Convert a JSON array of equal-length number rows to a matrix. An empty array gives `0 x columns`.
fn rows(value: &Value, columns: usize) -> Array2<f64> {
    let list = value.as_array().unwrap();
    let mut matrix = Array2::zeros((list.len(), columns));
    for (mut row, item) in matrix.rows_mut().into_iter().zip(list) {
        row.assign(&floats(item));
    }
    matrix
}

/// Convert a JSON array of zero-based indices to a vector.
fn indices(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| usize::try_from(item.as_u64().unwrap()).unwrap())
        .collect()
}

/// Build a box from a JSON object with `lower` and `upper` lists.
fn design_box(value: &Value) -> DesignBox {
    DesignBox::new(floats(&value["lower"]), floats(&value["upper"])).unwrap()
}

/// Build a planar cut from a JSON object with `anchor`, `inward_normal`, and `normalization`.
fn cut(value: &Value) -> PlanarCut {
    PlanarCut::new(
        floats(&value["anchor"]),
        floats(&value["inward_normal"]),
        floats(&value["normalization"]),
    )
    .unwrap()
}

/// Return the cuts of a fixture in vector order: the older cuts, then the new cut.
fn fixture_cuts(fixture: &Value) -> Vec<PlanarCut> {
    let mut cuts: Vec<PlanarCut> = fixture["older_cuts"]
        .as_array()
        .unwrap()
        .iter()
        .map(cut)
        .collect();
    cuts.push(cut(&fixture["new_cut"]));
    cuts
}

/// Assert that `actual` equals the box `expected` within `TOLERANCE` in every bound.
fn assert_box_close(actual: &DesignBox, expected: &Value, context: &str) {
    let expected = design_box(expected);
    for (value, reference) in actual
        .lower()
        .iter()
        .chain(actual.upper())
        .zip(expected.lower().iter().chain(expected.upper()))
    {
        assert!(
            (value - reference).abs() <= TOLERANCE,
            "{context}: sampling box {actual:?}, expected {expected:?}"
        );
    }
}

/// Check every function-level case of one fixture: `prune_planar_cuts_by_witness` on the older cuts and the new
/// cut with the witness rows of each source. Kept indices compare exactly, witnesses within `TOLERANCE`.
fn check_function_level(fixture: &Value) {
    let bounds = design_box(&fixture["bounds"]);
    let cuts = fixture_cuts(fixture);
    for case in fixture["function_level"].as_array().unwrap() {
        let context = format!("fixture {} rows {}", fixture["name"], case["name"]);
        let evidence = rows(&case["evidence"], bounds.dimension());
        let is_new: Vec<bool> = case["is_new"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item.as_bool().unwrap())
            .collect();
        let (kept, witnesses) = prune_planar_cuts_by_witness(
            &cuts,
            &bounds,
            case["redundancy_margin"].as_f64().unwrap(),
            &[],
            evidence.view(),
            &is_new,
        )
        .unwrap();
        let expected: Vec<PlanarCut> = indices(&case["kept"])
            .into_iter()
            .map(|index| cuts[index].clone())
            .collect();
        assert_eq!(kept, expected, "{context}");
        check_witnesses(&witnesses, &case["witnesses"], &context);
    }
}

/// Compare stored witnesses with the vector entries: a point list, or `{"state": "unavailable"}` for none.
fn check_witnesses(witnesses: &[Option<Array1<f64>>], expected: &Value, context: &str) {
    let expected = expected.as_array().unwrap();
    assert_eq!(witnesses.len(), expected.len(), "{context}");
    for (witness, reference) in witnesses.iter().zip(expected) {
        if reference.is_array() {
            let point = witness.as_ref().expect("a witness");
            let reference = floats(reference);
            assert!(
                point
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| (a - b).abs() <= TOLERANCE),
                "{context}: witness {point}, expected {reference}"
            );
        } else {
            assert_eq!(reference["state"], "unavailable", "{context}");
            assert!(witness.is_none(), "{context}: unexpected witness");
        }
    }
}

/// Build the region of a fixture with `rule` and `source`: envelope equal to the domain, the older cuts, the
/// stored evidence rows, and a detailed pass at every cut-adding update.
fn fixture_region(
    fixture: &Value,
    rule: PlanarRedundancyRule,
    source: PlanarWitnessSource,
) -> PlanarRegion {
    let bounds = design_box(&fixture["bounds"]);
    let older: Vec<PlanarCut> = fixture["older_cuts"]
        .as_array()
        .unwrap()
        .iter()
        .map(cut)
        .collect();
    let options = PlanarRegionOptions {
        redundancy_rule: rule,
        witness_source: source,
        check_redundancy_cadence: usize::try_from(
            fixture["check_redundancy_cadence"].as_u64().unwrap(),
        )
        .unwrap(),
        ..Default::default()
    };
    let stored = rows(&fixture["stored_evidence"], bounds.dimension());
    PlanarRegion::from_box(bounds, design_box(&fixture["envelope"]), older)
        .unwrap()
        .with_options(options)
        .unwrap()
        .with_evidence(stored.view())
        .unwrap()
}

/// Run one region-level case of a fixture with the source `source`, and compare the sampling box before the
/// update, the kept cuts, the probe labels, and the sampling box after the update with the vector.
fn check_region_case(fixture: &Value, case: &Value, source: PlanarWitnessSource) {
    let rule = PlanarRedundancyRule::parse(case["redundancy_rule"].as_str().unwrap()).unwrap();
    let context = format!(
        "fixture {} rule {} source {}",
        fixture["name"],
        rule.as_str(),
        source.as_str()
    );
    let cuts = fixture_cuts(fixture);
    let region = fixture_region(fixture, rule, source);
    // Reading the box first stores the coordinate-bound optima of its linear programs (fixture B).
    assert_box_close(
        region.sampling_box(),
        &case["sampling_box_before"],
        &context,
    );
    let dimension = region.bounds().dimension();
    let updated = region
        .updated(
            Array2::zeros((0, dimension)).view(),
            &[cut(&fixture["new_cut"])],
            false,
        )
        .unwrap();
    let expected: Vec<PlanarCut> = indices(&case["kept"])
        .into_iter()
        .map(|index| cuts[index].clone())
        .collect();
    assert_eq!(updated.cuts(), expected.as_slice(), "{context}");
    let kept_anchors = rows(&case["kept_anchors"], dimension);
    for (kept, anchor) in updated.cuts().iter().zip(kept_anchors.rows()) {
        assert_eq!(kept.anchor().view(), anchor, "{context}");
    }
    let probes = rows(&case["probes"], dimension);
    let labels: Vec<bool> = case["probe_inside"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_bool().unwrap())
        .collect();
    assert_eq!(
        updated.classify(probes.view()).unwrap().is_inside.to_vec(),
        labels,
        "{context}"
    );
    assert_box_close(
        updated.sampling_box(),
        &case["sampling_box_after"],
        &context,
    );
}

/// Return the fixture of `G025-witness-source.json` with the given name.
fn witness_fixture(name: &str) -> Value {
    reference_vector("G025-witness-source.json")["fixtures"]
        .as_array()
        .unwrap()
        .iter()
        .find(|fixture| fixture["name"] == name)
        .unwrap()
        .clone()
}

/// The `Anchors` rows lose both older cuts of fixture A, which the `Evidence` rows and the exact rule keep.
///
/// Fixture A of `G025-witness-source.json`: domain and envelope `[0, 1]^2`, older cuts `x >= 0.2` and `y >= 0.2`,
/// stored rows `(0.3, 0.9)` and `(0.9, 0.3)`, and the new cut `x + y >= 0.9`. Both older cuts bound the region.
/// The stored rows project onto them inside the other cuts, so `Evidence` keeps all three cuts. The anchors
/// project to points that another cut excludes, so `Anchors` keeps only the new cut, and the region then accepts
/// the probe `(0.05, 0.95)`. The exact rule reads no projected row, so it keeps all three cuts with both sources.
/// The function-level cases check the witnesses of each source.
///
/// Regression: the source option must change only the witness rows of the witness rule.
#[test]
fn witness_source_anchors_removes_bounding_cuts_that_evidence_witnesses_keep() {
    let fixture = witness_fixture("A");
    check_function_level(&fixture);
    for case in fixture["region_level"].as_array().unwrap() {
        let source = PlanarWitnessSource::parse(case["witness_source"].as_str().unwrap()).unwrap();
        check_region_case(&fixture, case, source);
        if case["redundancy_rule"] == "exact" {
            check_region_case(&fixture, case, PlanarWitnessSource::Anchors);
        }
    }
}

/// A witness-rule removal discards the stored coordinate-bound optima, so the next sampling box is solved again.
///
/// Fixture B of `G025-witness-source.json`: older cuts `x >= 0.2` and `y - x >= 0.5`, which is not axis-aligned,
/// so the box `[0.2, 0.5] x [0.7, 1]` before the update comes from linear programs whose optima the region stores.
/// The new cut `2x + y >= 1` does not cut the old region, so every stored optimum satisfies it. With `Anchors`
/// both older cuts leave, and the box of the new cut alone is `[0, 1]^2`; reused optima would give the old box.
/// With `Evidence` all three cuts and the old box stay. The exact rule keeps the older cuts and removes the new
/// cut, which they imply by about `0.045`. The test also checks the default source, its names, and its parse error.
///
/// Regression: a witness-rule removal must not reuse stale bound optima.
#[test]
fn witness_rule_removal_discards_stale_sampling_box_optima() {
    let fixture = witness_fixture("B");
    check_function_level(&fixture);
    for case in fixture["region_level"].as_array().unwrap() {
        let source = PlanarWitnessSource::parse(case["witness_source"].as_str().unwrap()).unwrap();
        check_region_case(&fixture, case, source);
    }
    assert_eq!(
        PlanarRegionOptions::default().witness_source,
        PlanarWitnessSource::Evidence
    );
    assert_eq!(
        PlanarWitnessSource::parse("Anchors").unwrap(),
        PlanarWitnessSource::Anchors
    );
    assert_eq!(PlanarWitnessSource::Anchors.as_str(), "anchors");
    assert!(matches!(
        PlanarWitnessSource::parse("rows"),
        Err(RegionError::InvalidInput(message)) if message == "witness_source must be evidence or anchors"
    ));
}

/// `prune_planar_cuts_by_witness` returns the DesignOptPy results of `G023-witness-pruning.json`.
///
/// Domain `[0, 1]^2`, older cut `x >= 1/4` and current cut `y >= 1/4`. One row `(0.1, 0.1)` gives no witness, so
/// the older cut leaves and the current cut stays; with both cuts new, both stay; the row `(0.1, 0.5)` projects
/// onto the older plane at the witness `(0.25, 0.5)`. The exact detailed rule keeps both cuts.
///
/// Regression: the witness rule and its witnesses must match DesignOptPy, and the exact default must not change.
#[test]
fn witness_pruning_matches_the_reference_vector() {
    let vector = reference_vector("G023-witness-pruning.json");
    let bounds = design_box(&vector["bounds"]);
    let cuts: Vec<PlanarCut> = vector["cuts"].as_array().unwrap().iter().map(cut).collect();
    let (exact, _) = prune_planar_cuts(&cuts, &bounds, 1e-6, true, &[]).unwrap();
    let expected: Vec<PlanarCut> = indices(&vector["exact_kept"])
        .into_iter()
        .map(|index| cuts[index].clone())
        .collect();
    assert_eq!(exact, expected);
    for case in vector["cases"].as_array().unwrap() {
        let context = case["name"].to_string();
        let evidence = rows(&case["evidence"], bounds.dimension());
        let is_new: Vec<bool> = case["is_new"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item.as_bool().unwrap())
            .collect();
        let (kept, witnesses) = prune_planar_cuts_by_witness(
            &cuts,
            &bounds,
            case["redundancy_margin"].as_f64().unwrap(),
            &[],
            evidence.view(),
            &is_new,
        )
        .unwrap();
        let expected: Vec<PlanarCut> = indices(&case["kept"])
            .into_iter()
            .map(|index| cuts[index].clone())
            .collect();
        assert_eq!(kept, expected, "{context}");
        check_witnesses(&witnesses, &case["witnesses"], &context);
    }
}
