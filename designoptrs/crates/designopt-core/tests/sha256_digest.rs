//! Protects the SHA-256 digest of `designopt_core` against wrong constants, rotations, padding, and
//! a result that depends on how a message is split.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{Sha256, sha256_hex};

/// The digest reproduces published SHA-256 test vectors: the three messages of FIPS 180-2
/// appendix B (`abc`, the 448-bit message, and one million `a`), the empty message, and the
/// 896-bit message of the NIST example list. `sha256_hex` hashes the short messages in one piece;
/// `Sha256::update` and `finish` hash one million `a` added in pieces of 7 bytes and one rest.
/// The vectors cover one block, two blocks, the padding boundary, and a long message in uneven
/// pieces. Digests compare exactly.
///
/// Regression: a wrong constant, rotation, or padding rule, or a digest that depends on how the
/// message is split.
#[test]
fn sha256_matches_published_test_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_eq!(
        sha256_hex(
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
        ),
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
    );
    // One million repetitions of `a`, added in pieces of 7 bytes and one rest.
    let mut hash = Sha256::default();
    let piece = [b'a'; 7];
    for _ in 0..(1_000_000 / 7) {
        hash.update(&piece);
    }
    hash.update(&piece[..1_000_000 % 7]);
    let text: String = hash
        .finish()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(
        text,
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}
