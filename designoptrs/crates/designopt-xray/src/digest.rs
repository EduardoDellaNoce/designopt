//! The SHA-256 digest of stored observations, for configuration stamps.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Sha256;
use ndarray::ArrayView2;
use serde::{Deserialize, Serialize};

/// The shape of stored observations and the SHA-256 digest of their exact bits.
///
/// A configuration stamp holds this record instead of the stored values, so a stamp stays small and costs no
/// number formatting. The record of one [`XRaySampleData`](crate::XRaySampleData) is computed once and shared by
/// its clones.
///
/// SHA-256 (Secure Hash Algorithm 2 with a 256-bit output, FIPS 180-4) maps a byte message of any length to
/// 32 bytes. Equal messages give equal digests. Different messages give the same digest only by a collision. No
/// SHA-256 collision is known, and the chance of an accidental collision among `n` different observation sets is
/// below `n * n / 2^257`. Equal digests therefore identify equal observations for the freshness checks. The digest
/// is not a signature: a person who edits a session file can also write a matching digest. An import computes it
/// again from the imported observations, so a stamp cannot claim other rows than the file holds.
///
/// The hashed message holds the row count and the three column counts, then every value of the design,
/// performance, and physical matrices in row-major order. Each count is a 64-bit unsigned integer and each value
/// is the 64-bit pattern of the float, both little-endian. The counts fix where each matrix starts, so the same
/// values in another shape give another message. The bit pattern keeps every distinction, also `-0.0` against
/// `0.0` and the sign of infinity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationDigest {
    /// The number of stored rows.
    pub rows: usize,
    /// The number of design columns, one per design variable.
    pub design_columns: usize,
    /// The number of performance measure columns, one per performance quantity.
    pub performance_columns: usize,
    /// The number of physical measure columns, one per physical quantity.
    pub physical_columns: usize,
    /// The SHA-256 digest of the counts and values, as 64 lowercase hexadecimal digits.
    pub sha256: String,
}

impl ObservationDigest {
    /// Return the shape and the digest of three row-aligned observation matrices.
    ///
    /// Inputs: the design rows and the performance and physical measures, with the same row count.
    /// Values can be any float, including infinity.
    /// The cost is one pass over the values, without a copy of them.
    pub(crate) fn of(
        design: ArrayView2<'_, f64>,
        performance: ArrayView2<'_, f64>,
        physical: ArrayView2<'_, f64>,
    ) -> Self {
        let mut hash = Sha256::new();
        // `usize` has at most 64 bits on every supported target, so the conversion keeps the value.
        for count in [
            design.nrows(),
            design.ncols(),
            performance.ncols(),
            physical.ncols(),
        ] {
            hash.update(&(count as u64).to_le_bytes());
        }
        for matrix in [design, performance, physical] {
            hash_values(&mut hash, matrix);
        }
        Self {
            rows: design.nrows(),
            design_columns: design.ncols(),
            performance_columns: performance.ncols(),
            physical_columns: physical.ncols(),
            sha256: hexadecimal(&hash.finish()),
        }
    }
}

/// Add the bit patterns of all values of `matrix` to `hash`, in row-major order.
fn hash_values(hash: &mut Sha256, matrix: ArrayView2<'_, f64>) {
    // A standard-layout matrix holds its values in row-major order in one slice. `iter` visits
    // the same logical row-major order for every other memory layout.
    match matrix.as_slice() {
        Some(values) => hash_value_sequence(hash, values.iter()),
        None => hash_value_sequence(hash, matrix.iter()),
    }
}

/// Add the bit patterns of a value sequence to `hash`, through a small buffer of whole blocks.
fn hash_value_sequence<'a>(hash: &mut Sha256, values: impl Iterator<Item = &'a f64>) {
    const VALUES_PER_UPDATE: usize = 512;
    let mut buffer = [0u8; 8 * VALUES_PER_UPDATE];
    let mut filled = 0;
    for value in values {
        buffer[filled..filled + 8].copy_from_slice(&value.to_bits().to_le_bytes());
        filled += 8;
        if filled == buffer.len() {
            hash.update(&buffer);
            filled = 0;
        }
    }
    hash.update(&buffer[..filled]);
}

/// Write bytes as lowercase hexadecimal digits, two per byte.
pub(crate) fn hexadecimal(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(2 * bytes.len());
    for byte in bytes {
        text.push(char::from(DIGITS[usize::from(byte >> 4)]));
        text.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    text
}
