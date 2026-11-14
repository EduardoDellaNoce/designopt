//! Archive behavior: exact numerical bits, missing metadata, schema checks, and bounded input.

use designopt_io::archive::{
    ArchiveCompression, ArchiveLimits, MetadataValue, Number, NumericArray, RunArchive,
    decode_archive, encode_archive, encode_archive_with_compression, read_archive, write_archive,
};
use std::io::{Cursor, Write};

/// Make a small ZIP fixture from named bytes. Tests own this in-memory container.
fn zip_fixture(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for &(name, data) in entries {
        writer
            .start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        writer.write_all(data).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

/// Round-trip special numbers, signed zero, empty arrays, and missing metadata through a temporary archive.
#[test]
fn run_archive_preserves_numerical_bits_and_missing_values() {
    let values = vec![
        0.0,
        -0.0,
        1.25,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8_0000_0000_0042),
    ];
    let mut run = RunArchive::default();
    run.arrays.insert(
        "samples".into(),
        NumericArray::new(vec![2, 3], values.clone()).unwrap(),
    );
    run.arrays.insert(
        "unprocessed".into(),
        NumericArray::new(vec![0, 4], vec![]).unwrap(),
    );
    run.metadata
        .insert("elapsed".into(), MetadataValue::Missing);
    run.metadata.insert(
        "objective".into(),
        MetadataValue::Number(Number::PositiveInfinity),
    );
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("run.zip");
    write_archive(&path, &run, &ArchiveLimits::default()).unwrap();
    let restored = read_archive(path, &ArchiveLimits::default()).unwrap();
    assert_eq!(restored.metadata, run.metadata);
    assert_eq!(restored.arrays["samples"].shape, vec![2, 3]);
    assert_eq!(
        restored.arrays["samples"]
            .values
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert!(restored.arrays["unprocessed"].values.is_empty());
}

/// A stored archive decodes to the same bits as a deflated archive and is larger for repeated values.
/// The compressed byte limit applies to the stored size, so it can reject a stored archive that fits deflated.
/// This regression protects the uncompressed encoding option and its file-size limit.
#[test]
fn stored_archives_keep_bits_and_their_larger_size_meets_the_file_limit() {
    let values: Vec<f64> = (0..4096)
        .map(|index| {
            if index % 3 == 0 {
                f64::NEG_INFINITY
            } else {
                -0.0
            }
        })
        .collect();
    let mut run = RunArchive::default();
    run.arrays.insert(
        "deficits".into(),
        NumericArray::new(vec![4096], values.clone()).unwrap(),
    );
    let limits = ArchiveLimits::default();
    let deflated = encode_archive(&run, &limits).unwrap();
    let stored =
        encode_archive_with_compression(&run, &limits, ArchiveCompression::Stored).unwrap();
    assert!(stored.len() > 8 * values.len() && deflated.len() < stored.len());
    let restored = decode_archive(&stored, &limits).unwrap();
    assert_eq!(
        restored.arrays["deficits"]
            .values
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let mut limited = limits.clone();
    limited.zip.max_file_bytes = deflated.len();
    assert!(encode_archive(&run, &limited).is_ok());
    assert!(encode_archive_with_compression(&run, &limited, ArchiveCompression::Stored).is_err());
}

/// Reject traversal, unknown fields, wrong types, unsupported schema, and inconsistent array lengths.
#[test]
fn malformed_archives_are_rejected_before_array_use() {
    let limits = ArchiveLimits::default();
    let manifests = [
        r#"{"schema":2,"metadata":{},"arrays":{}}"#,
        r#"{"schema":1,"metadata":{},"arrays":{},"extra":1}"#,
        r#"{"schema":"1","metadata":{},"arrays":{}}"#,
        r#"{"schema":1,"metadata":{},"arrays":{"x":{"dtype":"f32-le","shape":[1]}}}"#,
        r#"{"schema":1,"metadata":{},"arrays":{"x":{"dtype":"f64-le","shape":[9999999999999999999,99]}}}"#,
    ];
    for manifest in manifests {
        assert!(
            decode_archive(
                &zip_fixture(&[("manifest.json", manifest.as_bytes())]),
                &limits
            )
            .is_err()
        );
    }
    let good = br#"{"schema":1,"metadata":{},"arrays":{}}"#;
    assert!(
        decode_archive(
            &zip_fixture(&[("manifest.json", good), ("../outside", b"x")]),
            &limits
        )
        .is_err()
    );
    let wrong = br#"{"schema":1,"metadata":{},"arrays":{"x":{"dtype":"f64-le","shape":[2]}}}"#;
    assert!(
        decode_archive(
            &zip_fixture(&[("manifest.json", wrong), ("arrays/x.f64le", &[0; 8])]),
            &limits
        )
        .is_err()
    );
    let mut limited = limits.clone();
    limited.zip.max_file_bytes = 1;
    assert!(decode_archive(&zip_fixture(&[("manifest.json", good)]), &limited).is_err());
    limited.max_arrays = 0;
    assert!(limited.validate().is_err());
    let mut run = RunArchive::default();
    run.arrays.insert(
        "../x".into(),
        NumericArray::new(vec![1], vec![1.0]).unwrap(),
    );
    assert!(encode_archive(&run, &limits).is_err());
}
