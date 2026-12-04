//! Versioned run archives with typed metadata and little-endian floating-point arrays.
//!
//! Schema 1 has one `manifest.json` and one `arrays/NAME.f64le` entry per array.
//! Arrays use row-major order. Binary storage retains NaN payloads, infinities, and signed zero.
//! The manifest rejects unknown fields and invalid scalar tags. Files are never extracted.
//! The reader rejects duplicate entry names, symbolic links, absolute paths, backslashes, drive syntax, and parent
//! traversal, and it rejects multi-disk and ZIP64 containers; the default byte limits do not need ZIP64 addressing.
//! Use an archive when a value must survive bit for bit: NaN payloads, signed zero, and empty shapes of any rank.

pub use crate::bounded_zip::ZipLimits;
use crate::bounded_zip::{checked_zip, read_bounded, read_bounded_expected};
use crate::{Result, invalid, io_error};
use ndarray::{ArrayD, ArrayViewD, IxDyn};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{Cursor, Write};
use std::path::Path;
use zip::write::SimpleFileOptions;

/// Archive schema implemented by this crate. Other versions are rejected.
pub const ARCHIVE_SCHEMA: u32 = 1;

/// Number of array values that the encoder converts to bytes before one ZIP write.
/// The decoded floating-point bits do not depend on the chunk size. The compressed bytes and the encoded size can:
/// the deflate encoder can split its blocks at other places when its input arrives in other pieces.
const VALUES_PER_WRITE: usize = 8192;

/// ZIP compression method for every entry that the encoder writes.
///
/// The reader accepts both methods. It reads each entry by name and checks its expanded size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ArchiveCompression {
    /// Compress with deflate. This is the default and gives the smallest files.
    /// Labels, repeated values, and infinite deficits compress well. Random coordinates compress little.
    #[default]
    Deflated,
    /// Store bytes without compression. Encoding is faster, and the file is larger.
    /// A larger file reaches the `max_file_bytes` limit sooner.
    /// The encoder can then reject an archive whose deflated form fits the same limit.
    Stored,
}

/// A tagged scalar. JSON never has to approximate a nonfinite floating-point value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", deny_unknown_fields)]
pub enum Number {
    /// A finite double-precision value. Archive validation rejects a nonfinite payload.
    Finite(f64),
    /// An unavailable or undefined numerical result, distinct from missing metadata.
    NaN,
    /// Positive infinity.
    PositiveInfinity,
    /// Negative infinity.
    NegativeInfinity,
}

impl Number {
    /// Tag any `f64` value. NaN payload bits belong in a numerical array when they matter.
    pub fn from_f64(value: f64) -> Self {
        if value.is_nan() {
            Self::NaN
        } else if value == f64::INFINITY {
            Self::PositiveInfinity
        } else if value == f64::NEG_INFINITY {
            Self::NegativeInfinity
        } else {
            Self::Finite(value)
        }
    }

    /// Return the represented `f64`. NaN returns the platform's canonical NaN.
    pub fn to_f64(&self) -> f64 {
        match self {
            Self::Finite(value) => *value,
            Self::NaN => f64::NAN,
            Self::PositiveInfinity => f64::INFINITY,
            Self::NegativeInfinity => f64::NEG_INFINITY,
        }
    }
}

/// Typed, nonrecursive run metadata. Missing values do not become numeric zero.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", deny_unknown_fields)]
pub enum MetadataValue {
    /// The measurement or processing result is unavailable.
    Missing,
    /// A Boolean condition or option.
    Bool(bool),
    /// A signed integer, such as a termination code.
    Integer(i64),
    /// An unsigned integer, such as a count or random seed.
    Unsigned(u64),
    /// A tagged floating-point scalar.
    Number(Number),
    /// UTF-8 text, such as an algorithm name or termination reason.
    Text(String),
}

/// An arbitrary-rank, row-major double-precision array, including empty arrays and scalars.
#[derive(Clone, Debug)]
pub struct NumericArray {
    /// Coordinate lengths. An empty shape denotes one scalar.
    pub shape: Vec<usize>,
    /// Row-major values. Their count must equal the product of shape lengths.
    pub values: Vec<f64>,
}

impl NumericArray {
    /// Construct an array after checking rank, shape multiplication, and element count.
    /// Empty dimensions are valid. The maximum rank is 32.
    pub fn new(shape: Vec<usize>, values: Vec<f64>) -> Result<Self> {
        if element_count(&shape)? != values.len() {
            return Err(invalid("array shape does not match its value count"));
        }
        Ok(Self { shape, values })
    }

    /// Copy an ndarray view into row-major archive storage, retaining every value bit pattern.
    pub fn from_ndarray(values: ArrayViewD<'_, f64>) -> Self {
        Self {
            shape: values.shape().to_vec(),
            values: values.iter().copied().collect(),
        }
    }

    /// Validate and copy this array into an owned ndarray with the same dimensions.
    pub fn to_ndarray(&self) -> Result<ArrayD<f64>> {
        if element_count(&self.shape)? != self.values.len() {
            return Err(invalid("array shape does not match its value count"));
        }
        ArrayD::from_shape_vec(IxDyn(&self.shape), self.values.clone())
            .map_err(|e| invalid(e.to_string()))
    }
}

/// A complete numerical run. Array names must use ASCII letters, digits, underscores, or hyphens.
#[derive(Clone, Debug, Default)]
pub struct RunArchive {
    /// Typed application metadata. The caller defines its meaning.
    pub metadata: BTreeMap<String, MetadataValue>,
    /// Named numerical arrays. Use separate arrays for optional diagnostics.
    pub arrays: BTreeMap<String, NumericArray>,
}

/// Limits applied before deserializing metadata or allocating numerical arrays.
#[derive(Clone, Debug)]
pub struct ArchiveLimits {
    /// ZIP input and expanded byte limits.
    pub zip: ZipLimits,
    /// Maximum JSON manifest length in bytes.
    pub max_manifest_bytes: usize,
    /// Maximum array count.
    pub max_arrays: usize,
    /// Maximum metadata item count.
    pub max_metadata: usize,
}

impl Default for ArchiveLimits {
    /// Return 1 MiB metadata, 128 arrays, 1024 metadata items, and default ZIP limits.
    fn default() -> Self {
        Self {
            zip: ZipLimits::default(),
            max_manifest_bytes: 1024 * 1024,
            max_arrays: 128,
            max_metadata: 1024,
        }
    }
}

impl ArchiveLimits {
    /// Reject zero limits, unrepresentable sentinels, and a manifest larger than one ZIP entry.
    pub fn validate(&self) -> Result<()> {
        self.zip.validate()?;
        if self.max_manifest_bytes == 0
            || self.max_manifest_bytes > self.zip.max_entry_bytes
            || self.max_arrays == 0
            || self.max_metadata == 0
        {
            return Err(invalid(
                "archive limits must be positive; manifest must fit one ZIP entry",
            ));
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: u32,
    metadata: BTreeMap<String, MetadataValue>,
    arrays: BTreeMap<String, ArrayDescriptor>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ArrayDescriptor {
    dtype: String,
    shape: Vec<usize>,
}

/// Calculate an array's element count, rejecting overflow and rank above 32.
fn element_count(shape: &[usize]) -> Result<usize> {
    if shape.len() > 32 {
        return Err(invalid("array rank exceeds 32"));
    }
    // A zero dimension retains an empty array. Multiplication must remain representable.
    let mut count = 1usize;
    for &length in shape {
        count = count
            .checked_mul(length)
            .ok_or_else(|| invalid("array shape overflows addressable memory"))?;
    }
    Ok(count)
}

/// Validate archive keys and tagged metadata before serialization or after bounded deserialization.
fn validate_manifest(manifest: &Manifest, limits: &ArchiveLimits) -> Result<()> {
    if manifest.schema != ARCHIVE_SCHEMA {
        return Err(invalid("unsupported run archive schema"));
    }
    if manifest.arrays.len() > limits.max_arrays || manifest.metadata.len() > limits.max_metadata {
        return Err(invalid("archive array or metadata count exceeds its limit"));
    }
    for name in manifest.arrays.keys() {
        if name.is_empty()
            || name.len() > 128
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
        {
            return Err(invalid(
                "array names require 1..=128 ASCII letters, digits, underscores, or hyphens",
            ));
        }
    }
    for (name, value) in &manifest.metadata {
        if name.is_empty() || name.len() > 256 {
            return Err(invalid("metadata keys require 1..=256 UTF-8 bytes"));
        }
        if let MetadataValue::Number(Number::Finite(value)) = value
            && !value.is_finite()
        {
            return Err(invalid("finite metadata tag contains a nonfinite value"));
        }
    }
    Ok(())
}

/// Read a schema-1 run archive from a file, within `limits`.
/// Return typed metadata and bit-exact arrays. Reject unknown entries and malformed dimensions.
pub fn read_archive(path: impl AsRef<Path>, limits: &ArchiveLimits) -> Result<RunArchive> {
    limits.validate()?;
    let file = std::fs::File::open(path).map_err(|e| io_error("open run archive", e))?;
    let bytes = read_bounded(file, limits.zip.max_file_bytes)?;
    decode_archive(&bytes, limits)
}

/// Decode bounded ZIP bytes into a run archive without creating files.
/// Only declared `f64-le` arrays and one strict schema-1 manifest are accepted.
pub fn decode_archive(bytes: &[u8], limits: &ArchiveLimits) -> Result<RunArchive> {
    limits.validate()?;
    let mut zip = checked_zip(bytes, &limits.zip)?;
    let manifest: Manifest = {
        let entry = zip
            .by_name("manifest.json")
            .map_err(|e| io_error("find run manifest", e))?;
        if entry.size() > limits.max_manifest_bytes as u64 {
            return Err(invalid("manifest exceeds its byte limit"));
        }
        let data = read_bounded(entry, limits.max_manifest_bytes)?;
        serde_json::from_slice(&data).map_err(|e| invalid(format!("invalid run manifest: {e}")))?
    };
    validate_manifest(&manifest, limits)?;
    if zip.len() != manifest.arrays.len() + 1 {
        return Err(invalid("archive entries do not match the manifest"));
    }
    let mut arrays = BTreeMap::new();
    for (name, descriptor) in manifest.arrays {
        if descriptor.dtype != "f64-le" {
            return Err(invalid("unsupported archive array type"));
        }
        let count = element_count(&descriptor.shape)?;
        let expected = count
            .checked_mul(8)
            .ok_or_else(|| invalid("array byte length overflow"))?;
        if expected > limits.zip.max_entry_bytes {
            return Err(invalid("array exceeds its byte limit"));
        }
        let entry = zip
            .by_name(&format!("arrays/{name}.f64le"))
            .map_err(|e| io_error("find numerical array", e))?;
        if entry.size() != expected as u64 {
            return Err(invalid("array byte length does not match its shape"));
        }
        let data = read_bounded_expected(entry, expected, expected)?;
        if data.len() != expected {
            return Err(invalid("truncated numerical array"));
        }
        let values = data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| f64::from_le_bytes(*chunk))
            .collect();
        arrays.insert(
            name,
            NumericArray {
                shape: descriptor.shape,
                values,
            },
        );
    }
    Ok(RunArchive {
        metadata: manifest.metadata,
        arrays,
    })
}

/// Encode typed metadata and row-major arrays into a bounded, deflated schema-1 ZIP container.
/// All floating-point array bit patterns are preserved. Invalid shapes and limits return errors.
/// This is `encode_archive_with_compression` with `ArchiveCompression::Deflated`.
pub fn encode_archive(run: &RunArchive, limits: &ArchiveLimits) -> Result<Vec<u8>> {
    encode_archive_with_compression(run, limits, ArchiveCompression::Deflated)
}

/// Encode typed metadata and row-major arrays with the selected ZIP compression method.
///
/// `run` holds the metadata and arrays. `limits` bounds item counts, manifest size, entry sizes,
/// the expanded total, and the final compressed file size. `compression` applies to every entry.
/// Return the ZIP bytes, or an error for invalid names, shapes, or exceeded limits.
/// All floating-point array bit patterns are preserved with either method.
pub fn encode_archive_with_compression(
    run: &RunArchive,
    limits: &ArchiveLimits,
    compression: ArchiveCompression,
) -> Result<Vec<u8>> {
    limits.validate()?;
    if run.arrays.len() > limits.max_arrays
        || run.metadata.len() > limits.max_metadata
        || run.arrays.len().saturating_add(1) > limits.zip.max_entries
    {
        return Err(invalid("archive item count exceeds its limit"));
    }
    // Bound caller-owned metadata before copying it into the manifest.
    // JSON escaping can enlarge the encoded text, which is checked again below.
    let mut source_text = 0usize;
    for (key, value) in &run.metadata {
        let text_bytes = match value {
            MetadataValue::Text(text) => text.len(),
            _ => 0,
        };
        source_text = source_text
            .checked_add(key.len())
            .and_then(|n| n.checked_add(text_bytes))
            .ok_or_else(|| invalid("manifest text length overflow"))?;
    }
    for (key, array) in &run.arrays {
        source_text = source_text
            .checked_add(key.len())
            .ok_or_else(|| invalid("manifest text length overflow"))?;
        element_count(&array.shape)?;
    }
    if source_text > limits.max_manifest_bytes {
        return Err(invalid("manifest source text exceeds its byte limit"));
    }
    let manifest = Manifest {
        schema: ARCHIVE_SCHEMA,
        metadata: run.metadata.clone(),
        arrays: run
            .arrays
            .iter()
            .map(|(key, array)| {
                (
                    key.clone(),
                    ArrayDescriptor {
                        dtype: "f64-le".into(),
                        shape: array.shape.clone(),
                    },
                )
            })
            .collect(),
    };
    validate_manifest(&manifest, limits)?;
    let json = serde_json::to_vec(&manifest).map_err(|e| io_error("encode run manifest", e))?;
    if json.len() > limits.max_manifest_bytes {
        return Err(invalid("manifest exceeds its byte limit"));
    }
    let mut total = json.len();
    for array in run.arrays.values() {
        let count = element_count(&array.shape)?;
        if count != array.values.len() {
            return Err(invalid("array shape does not match its value count"));
        }
        let bytes = count
            .checked_mul(8)
            .ok_or_else(|| invalid("array byte length overflow"))?;
        if bytes > limits.zip.max_entry_bytes {
            return Err(invalid("array exceeds its byte limit"));
        }
        total = total
            .checked_add(bytes)
            .ok_or_else(|| invalid("archive byte length overflow"))?;
    }
    if total > limits.zip.max_total_bytes {
        return Err(invalid("archive exceeds its expanded byte limit"));
    }
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let method = match compression {
        ArchiveCompression::Deflated => zip::CompressionMethod::Deflated,
        ArchiveCompression::Stored => zip::CompressionMethod::Stored,
    };
    let options = SimpleFileOptions::default().compression_method(method);
    zip.start_file("manifest.json", options)
        .map_err(|e| io_error("write manifest entry", e))?;
    zip.write_all(&json)
        .map_err(|e| io_error("write manifest data", e))?;
    // Convert values to little-endian bytes in chunks. One write per chunk keeps writer calls few.
    let mut chunk_bytes = Vec::new();
    for (name, array) in &run.arrays {
        zip.start_file(format!("arrays/{name}.f64le"), options)
            .map_err(|e| io_error("write array entry", e))?;
        for chunk in array.values.chunks(VALUES_PER_WRITE) {
            chunk_bytes.clear();
            for value in chunk {
                chunk_bytes.extend_from_slice(&value.to_le_bytes());
            }
            zip.write_all(&chunk_bytes)
                .map_err(|e| io_error("write numerical value", e))?;
        }
    }
    let bytes = zip
        .finish()
        .map_err(|e| io_error("finish run archive", e))?
        .into_inner();
    if bytes.len() > limits.zip.max_file_bytes {
        return Err(invalid("archive exceeds its compressed byte limit"));
    }
    Ok(bytes)
}

/// Validate and encode a deflated run, then replace `path` with its ZIP bytes.
/// The caller owns the destination. Parent directories must already exist.
/// This is `write_archive_with_compression` with `ArchiveCompression::Deflated`.
pub fn write_archive(
    path: impl AsRef<Path>,
    run: &RunArchive,
    limits: &ArchiveLimits,
) -> Result<()> {
    write_archive_with_compression(path, run, limits, ArchiveCompression::Deflated)
}

/// Validate and encode a run with the selected compression, then replace `path` with its ZIP bytes.
/// Inputs and limits follow `encode_archive_with_compression`. Parent directories must already exist.
/// An encoding error returns before the destination changes.
pub fn write_archive_with_compression(
    path: impl AsRef<Path>,
    run: &RunArchive,
    limits: &ArchiveLimits,
    compression: ArchiveCompression,
) -> Result<()> {
    let bytes = encode_archive_with_compression(run, limits, compression)?;
    std::fs::write(path, bytes).map_err(|e| io_error("write run archive", e))
}
