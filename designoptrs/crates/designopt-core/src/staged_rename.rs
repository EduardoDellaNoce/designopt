//! Rename staged output onto its destination, with a short retry of a rename that Windows refuses.
//!
//! Behavior: [`rename_staged`] renames a complete staged file or folder onto its destination with
//! `std::fs::rename`. [`retry_staged_rename`] applies the same rule to any one rename attempt, for example
//! `tempfile::NamedTempFile::persist`. On Windows, an attempt that fails with the access-denied error
//! (Windows error 5) or the sharing violation (Windows error 32) is tried again after waits of 10, 20, 40,
//! 80, 160, 320, 640, and 640 milliseconds: at most nine attempts and 1.91 s of waiting in all. The first
//! successful attempt ends the call. When the last attempt also fails, its error is returned unchanged. On
//! other systems, and for every other error, the functions make one attempt and return its result.
//!
//! Theory: Windows refuses to rename a file while another process holds it open without permission to delete
//! or rename it. A folder rename fails in the same way while a file in the folder is open. Virus scanners and
//! the search indexer open newly written files for a short time, usually well under one second, so a short
//! retry usually succeeds. Each wait doubles the previous one up to a cap (a bounded exponential backoff): a
//! short hold costs little time, and a longer hold is still covered. The bound keeps a lasting refusal, such
//! as a missing permission or a program that keeps the file open, from stalling the caller: the same error
//! arrives after about 2 s instead of at once. Other systems allow the rename of an open file, so the retry
//! rule does not apply there; there the error number 5 also means another error (an input or output error).
//! DesignOptPy `designoptpy.core.io.rename_staged` has the same behavior.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::io;
use std::path::Path;
use std::time::Duration;

/// Windows error code of the access-denied error (`ERROR_ACCESS_DENIED`).
const ERROR_ACCESS_DENIED: i32 = 5;

/// Windows error code of the sharing violation (`ERROR_SHARING_VIOLATION`).
const ERROR_SHARING_VIOLATION: i32 = 32;

/// Waits in milliseconds before each retry: 1910 ms in all.
const RETRY_WAITS_MILLISECONDS: [u64; 8] = [10, 20, 40, 80, 160, 320, 640, 640];

/// Rename the staged file or folder `staged` onto `destination`, and retry a rename that Windows refuses.
///
/// Inputs: a complete staged file or folder, and its final path on the same filesystem. An existing file at
/// `destination` is replaced; the rules of `std::fs::rename` apply to an existing folder.
/// Output: `Ok(())` after the rename. Errors: the `std::fs::rename` error of the last attempt, unchanged.
/// The retry rule is the one of the module documentation.
pub fn rename_staged(staged: &Path, destination: &Path) -> io::Result<()> {
    retry_staged_rename(|| std::fs::rename(staged, destination))
}

/// Run one rename attempt that publishes staged output, and retry it when Windows refuses it.
///
/// Input: `attempt`, a closure that makes one complete rename attempt and returns its result; it is called
/// again for each retry, so it must be able to repeat the attempt (for `NamedTempFile::persist`, keep the
/// file that a failed attempt returns). Output: the value of the first successful attempt.
/// Errors: the error of the last attempt, unchanged. The retry rule is the one of the module documentation.
pub fn retry_staged_rename<T>(attempt: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    retry_staged_rename_with(cfg!(windows), std::thread::sleep, attempt)
}

/// Apply the retry rule with an explicit system test and wait function.
///
/// Inputs: `windows`, whether the Windows retry rule applies; `wait`, the function that waits for one
/// duration; `attempt`, one rename attempt. Output and errors: those of [`retry_staged_rename`].
/// The tests supply `windows` and `wait`, so they run on every system and do not sleep.
pub(crate) fn retry_staged_rename_with<T>(
    windows: bool,
    mut wait: impl FnMut(Duration),
    mut attempt: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    for milliseconds in RETRY_WAITS_MILLISECONDS {
        match attempt() {
            Err(error)
                if windows
                    && matches!(
                        error.raw_os_error(),
                        Some(ERROR_ACCESS_DENIED | ERROR_SHARING_VIOLATION)
                    ) =>
            {
                wait(Duration::from_millis(milliseconds));
            }
            result => return result,
        }
    }
    // The last attempt after the last wait: its result is returned unchanged.
    attempt()
}

#[cfg(test)]
#[path = "../tests/private/staged_rename_retry.rs"]
mod staged_rename_retry;
