//! Identify stored observations in configuration stamps by a SHA-256 digest of their exact bits.
//!
//! Behavior: `ObservationDigest::of` reads the three stored matrices once and returns their shape
//! and one 256-bit digest. A configuration stamp writes this record in place of every stored value,
//! so a stamp of a configuration with many stored rows stays small and costs no number formatting.
//!
//! Theory: SHA-256 (Secure Hash Algorithm 2 with a 256-bit output, defined in FIPS 180-4) maps a
//! byte message of any length to 32 bytes. Two equal messages always give the same digest. Two
//! different messages give the same digest only by a collision. No SHA-256 collision is known, and
//! the chance of an accidental collision among `n` different observation sets is below
//! `n * n / 2^257`, which is negligible for any number of sets that a computer can store. Equal
//! digests therefore identify equal observations for the freshness checks of X-Ray. The digest is
//! not a signature: a person who edits a session file can also write a matching digest. The import
//! checks compute it again from the imported observations, so a stamp cannot claim other rows than
//! the file holds.
//!
//! The hashed message holds the row count and the three column counts, then every value of the
//! design, performance, and physical matrices in row-major order. Each count is a 64-bit unsigned
//! integer and each value is the 64-bit pattern of the float, both in little-endian byte order.
//! The counts come first, so the message also fixes where each matrix starts. Two observation sets
//! with the same values in other shapes therefore give different messages. The bit pattern keeps
//! every distinction of the stored values, also `-0.0` against `0.0` and the sign of infinity.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::ArrayView2;
use serde::{Deserialize, Serialize};

/// The shape of stored observations and the SHA-256 digest of their exact bits.
///
/// A configuration stamp holds this record instead of the stored values. The record of one
/// `XRaySampleData` is computed once and shared by its clones.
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
    /// The SHA-256 digest of the counts and values (see the module documentation), as 64
    /// lowercase hexadecimal digits.
    pub sha256: String,
}

impl ObservationDigest {
    /// Return the shape and the digest of three row-aligned observation matrices.
    ///
    /// Inputs: the design rows and the performance and physical measures, with the same row count.
    /// Values can be any float, including infinity. Output: the record of this module.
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

/// The initial hash value of SHA-256: the first 32 bits of the fractional parts of the square
/// roots of the first eight prime numbers (FIPS 180-4, section 5.3.3).
const INITIAL_STATE: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// The round constants of SHA-256: the first 32 bits of the fractional parts of the cube roots of
/// the first 64 prime numbers (FIPS 180-4, section 4.2.2).
const ROUND_CONSTANTS: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// An incremental SHA-256 hash (FIPS 180-4).
///
/// Behavior: `update` adds message bytes in any pieces, and `finish` returns the 32-byte digest
/// of all added bytes. The digest does not depend on how the message is split into pieces.
///
/// Theory: SHA-256 splits the message into 64-byte blocks. A compression function mixes each
/// block into an eight-word state, starting from `INITIAL_STATE`. The last block is padded with
/// one `1` bit, zero bits, and the message length in bits, so that messages of different lengths
/// never share a padded form. The final state is the digest. This construction is called the
/// Merkle-Damgard construction.
pub(crate) struct Sha256 {
    /// The eight 32-bit words of the hash state after all complete blocks.
    state: [u32; 8],
    /// The bytes of the incomplete block that follows the complete blocks.
    pending: [u8; 64],
    /// The number of valid bytes in `pending`, below 64.
    pending_length: usize,
    /// The number of message bytes added so far.
    message_length: u64,
}

impl Sha256 {
    /// Start the hash of an empty message.
    pub(crate) fn new() -> Self {
        Self {
            state: INITIAL_STATE,
            pending: [0; 64],
            pending_length: 0,
            message_length: 0,
        }
    }

    /// Add the next bytes of the message.
    pub(crate) fn update(&mut self, mut bytes: &[u8]) {
        self.message_length = self.message_length.wrapping_add(bytes.len() as u64);
        if self.pending_length > 0 {
            let taken = bytes.len().min(64 - self.pending_length);
            self.pending[self.pending_length..self.pending_length + taken]
                .copy_from_slice(&bytes[..taken]);
            self.pending_length += taken;
            bytes = &bytes[taken..];
            if self.pending_length < 64 {
                return;
            }
            let block = self.pending;
            compress(&mut self.state, &block);
            self.pending_length = 0;
        }
        let (blocks, rest) = bytes.as_chunks::<64>();
        for block in blocks {
            compress(&mut self.state, block);
        }
        self.pending[..rest.len()].copy_from_slice(rest);
        self.pending_length = rest.len();
    }

    /// Pad the message and return its digest as 32 bytes, in big-endian word order.
    pub(crate) fn finish(mut self) -> [u8; 32] {
        let bit_length = self.message_length.wrapping_mul(8);
        // One `1` bit, then zero bits up to 8 bytes before a block end, then the bit length.
        let padding_length = if self.pending_length < 56 {
            56 - self.pending_length
        } else {
            120 - self.pending_length
        };
        let mut padding = [0u8; 72];
        padding[0] = 0x80;
        padding[padding_length..padding_length + 8].copy_from_slice(&bit_length.to_be_bytes());
        self.update(&padding[..padding_length + 8]);
        debug_assert_eq!(self.pending_length, 0);
        let mut digest = [0u8; 32];
        for (bytes, word) in digest.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *bytes = word.to_be_bytes();
        }
        digest
    }
}

/// Mix one 64-byte block into the hash state (FIPS 180-4, section 6.2.2).
fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
    // The message schedule: the 16 big-endian words of the block, then 48 words derived from them.
    let mut schedule = [0u32; 64];
    for (word, bytes) in schedule.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_be_bytes(*bytes);
    }
    for t in 16..64 {
        let s0 = schedule[t - 15].rotate_right(7)
            ^ schedule[t - 15].rotate_right(18)
            ^ (schedule[t - 15] >> 3);
        let s1 = schedule[t - 2].rotate_right(17)
            ^ schedule[t - 2].rotate_right(19)
            ^ (schedule[t - 2] >> 10);
        schedule[t] = schedule[t - 16]
            .wrapping_add(s0)
            .wrapping_add(schedule[t - 7])
            .wrapping_add(s1);
    }
    // Sixty-four rounds over the working variables a to h.
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for (constant, word) in ROUND_CONSTANTS.iter().zip(&schedule) {
        let word = *word;
        let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let choice = (e & f) ^ (!e & g);
        let first = h
            .wrapping_add(sum1)
            .wrapping_add(choice)
            .wrapping_add(*constant)
            .wrapping_add(word);
        let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let majority = (a & b) ^ (a & c) ^ (b & c);
        let second = sum0.wrapping_add(majority);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(first);
        d = c;
        c = b;
        b = a;
        a = first.wrapping_add(second);
    }
    for (word, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *word = word.wrapping_add(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return the hexadecimal SHA-256 digest of one message.
    fn digest_text(message: &[u8]) -> String {
        let mut hash = Sha256::new();
        hash.update(message);
        hexadecimal(&hash.finish())
    }

    /// The implementation reproduces published SHA-256 test vectors: the three messages of
    /// FIPS 180-2 appendix B (`abc`, the 448-bit message, and one million `a`), the empty
    /// message, and the 896-bit message of the NIST example list. This protects against a wrong
    /// constant, rotation, or padding rule. The vectors cover one block, two blocks, the padding
    /// boundary, and a long message added in uneven pieces.
    #[test]
    fn sha256_matches_published_test_vectors() {
        assert_eq!(
            digest_text(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            digest_text(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            digest_text(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            digest_text(
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
            ),
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
        );
        // One million repetitions of `a`, added in pieces of 7 bytes and one rest.
        let mut hash = Sha256::new();
        let piece = [b'a'; 7];
        for _ in 0..(1_000_000 / 7) {
            hash.update(&piece);
        }
        hash.update(&piece[..1_000_000 % 7]);
        assert_eq!(
            hexadecimal(&hash.finish()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }
}
