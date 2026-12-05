//! Histograms count values with the NumPy bin rules, and a histogram without finite values says so.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_plotting::{
    AxesOptions, DesignOptError, FigureOptions, HistogramBins, HistogramMarker, histogram_counts,
    histogram_svg,
};

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

/// Return the floats of a JSON array.
fn floats(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

/// Every case of the reference vector gives the `numpy.histogram` edges and counts.
#[test]
fn histogram_counts_match_numpy() {
    let vector = reference_vector("G262-histogram-bins.json");
    for case in vector["cases"].as_array().unwrap() {
        let values = floats(&case["values"]);
        let bins = match &case["bins"] {
            serde_json::Value::String(name) if name == "auto" => HistogramBins::Auto,
            serde_json::Value::String(name) if name == "integers" => HistogramBins::Integers,
            other => HistogramBins::Equal(other["equal"].as_u64().unwrap() as usize),
        };
        let histogram = histogram_counts(&values, bins).unwrap();
        let edges = floats(&case["edges"]);
        assert_eq!(histogram.edges.len(), edges.len(), "{case}");
        for (got, want) in histogram.edges.iter().zip(&edges) {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "{case}: edge {got} against {want}"
            );
        }
        let counts: Vec<usize> = case["counts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(histogram.counts, counts, "{case}");
        assert_eq!((histogram.finite, histogram.skipped), (values.len(), 0));
    }
}

/// A histogram without finite values shows a note, and integer bins reject fractions.
#[test]
fn histogram_without_finite_values_shows_a_note() {
    let plot = histogram_svg(
        &[f64::NAN, f64::INFINITY],
        HistogramBins::Auto,
        &[],
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (0, 2));
    assert!(plot.svg.contains(">No finite results</text>"));
    assert!(!plot.svg.contains("<rect x="));
    assert!(matches!(
        histogram_counts(&[1.0, 2.5], HistogramBins::Integers),
        Err(DesignOptError::InvalidInput(_))
    ));
    assert!(matches!(
        histogram_counts(&[1.0], HistogramBins::Equal(0)),
        Err(DesignOptError::InvalidInput(_))
    ));
    let plot = histogram_svg(
        &[1.0, 2.0, 2.0, f64::NAN],
        HistogramBins::Auto,
        &[HistogramMarker {
            value: 2.0,
            label: "Median".into(),
            dashed: true,
        }],
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (3, 1));
    assert_eq!(plot.svg.matches(">Median</text>").count(), 1);
}

/// Values whose bin edges coincide in floating point are an input error.
#[test]
fn histogram_rejects_bins_without_distinct_edges() {
    let large = 2f64.powi(52);
    for (values, bins) in [
        (vec![1e16], HistogramBins::Auto),
        (vec![f64::MAX], HistogramBins::Auto),
        (vec![1e16, 1e16 + 2.0], HistogramBins::Equal(10)),
        (vec![large], HistogramBins::Integers),
    ] {
        assert!(
            matches!(
                histogram_counts(&values, bins),
                Err(DesignOptError::InvalidInput(_))
            ),
            "{values:?} {bins:?}"
        );
    }
    assert!(matches!(
        histogram_svg(
            &[1e16],
            HistogramBins::Auto,
            &[],
            &FigureOptions::default(),
            &AxesOptions::default()
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
    for (values, bins) in [
        (vec![large], HistogramBins::Auto),
        (vec![large - 1.0], HistogramBins::Integers),
    ] {
        // At 2^52 the edges are still distinct, as in `numpy.histogram`.
        let histogram = histogram_counts(&values, bins).unwrap();
        assert!(histogram.edges.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(histogram.counts, [1]);
    }
}
