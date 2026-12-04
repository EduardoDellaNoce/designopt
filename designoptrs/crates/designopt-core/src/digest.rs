//! SHA-256 digests of byte messages, for identifiers that must stay distinct and reproducible.
//!
//! Behavior: [`Sha256`] adds message bytes in any pieces and returns the 32-byte digest of all
//! added bytes. [`sha256_hex`] returns the digest of one message as 64 lowercase hexadecimal
//! digits. Equal messages always give equal digests, on every platform and in every run.
//! DesignOptRs uses the digest to identify stored X-Ray observations and to shorten long export
//! folder names of batch figures without losing their distinction.
//!
//! Theory: SHA-256 (Secure Hash Algorithm 2 with a 256-bit output, defined in FIPS 180-4) maps a
//! byte message of any length to 32 bytes. Two different messages give the same digest only by
//! a collision. No SHA-256 collision is known, and the chance of an accidental collision among
//! `n` different messages is below `n * n / 2^257`, which is negligible for any number of
//! messages that a computer can store. Equal digests therefore identify equal messages in
//! practice.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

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
/// Behavior: [`Sha256::update`] adds message bytes in any pieces, and [`Sha256::finish`] returns
/// the 32-byte digest of all added bytes. The digest does not depend on how the message is split
/// into pieces. `Default` and [`Sha256::new`] both start the hash of an empty message.
///
/// Theory: SHA-256 splits the message into 64-byte blocks. A compression function mixes each
/// block into an eight-word state, starting from `INITIAL_STATE`. The last block is padded with
/// one `1` bit, zero bits, and the message length in bits, so that messages of different lengths
/// never share a padded form. The final state is the digest. This construction is called the
/// Merkle-Damgard construction.
#[derive(Debug, Clone)]
pub struct Sha256 {
    /// The eight 32-bit words of the hash state after all complete blocks.
    state: [u32; 8],
    /// The bytes of the incomplete block that follows the complete blocks.
    pending: [u8; 64],
    /// The number of valid bytes in `pending`, below 64.
    pending_length: usize,
    /// The number of message bytes added so far.
    message_length: u64,
}

impl Default for Sha256 {
    /// Start the hash of an empty message, as [`Sha256::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Start the hash of an empty message.
    ///
    /// Output: a hash whose [`Sha256::finish`] without any update returns the digest of the
    /// empty message, `e3b0c442...b855`.
    pub fn new() -> Self {
        Self {
            state: INITIAL_STATE,
            pending: [0; 64],
            pending_length: 0,
            message_length: 0,
        }
    }

    /// Add the next bytes of the message.
    ///
    /// Input: any byte slice, also an empty one. The message length is counted modulo `2^64`
    /// bytes, as FIPS 180-4 counts it in bits modulo `2^64`.
    pub fn update(&mut self, mut bytes: &[u8]) {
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

    /// Pad the message and return its digest.
    ///
    /// Output: the 32 digest bytes, the eight state words in big-endian byte order.
    pub fn finish(mut self) -> [u8; 32] {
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

/// Return the SHA-256 digest of one message as 64 lowercase hexadecimal digits.
///
/// Input: the message bytes, such as the UTF-8 bytes of a name. Output: the digest text, two
/// digits per byte, as Python `hashlib.sha256(bytes).hexdigest()` writes it.
///
/// Limits: the digest identifies a message; it is not a signature. A person who changes a message can
/// also compute its new digest, so a digest proves no origin and no integrity against an author.
pub fn sha256_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut hash = Sha256::new();
    hash.update(bytes);
    let digest = hash.finish();
    let mut text = String::with_capacity(2 * digest.len());
    for byte in digest {
        text.push(char::from(DIGITS[usize::from(byte >> 4)]));
        text.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    text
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
