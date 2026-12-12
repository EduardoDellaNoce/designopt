//! Rename staged output onto its destination, with a short retry of a rename that Windows refuses.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Windows error code of the access-denied error (`ERROR_ACCESS_DENIED`).
const ERROR_ACCESS_DENIED: i32 = 5;

/// Windows error code of the sharing violation (`ERROR_SHARING_VIOLATION`).
const ERROR_SHARING_VIOLATION: i32 = 32;

/// Waits in milliseconds before each retry: 1910 ms in all.
const RETRY_WAITS_MILLISECONDS: [u64; 8] = [10, 20, 40, 80, 160, 320, 640, 640];

/// Rename the staged file or folder `staged` onto `destination`, and retry a rename that Windows refuses.
///
/// `staged` is complete output; `destination` is its final path on the same filesystem. An existing file at
/// `destination` is replaced; the rules of `std::fs::rename` apply to an existing folder.
///
/// Windows refuses to rename a file while another process holds it open without permission to delete or
/// rename it, and a folder while a file in it is open. Virus scanners and the search indexer open new files
/// for a short time, usually well under one second, so a short retry usually succeeds. Each wait doubles the
/// previous one up to a cap (a bounded exponential backoff). The bound keeps a lasting refusal, such as a
/// missing permission, from stalling the caller. Other systems allow the rename of an open file.
///
/// Retry rule: on Windows, an attempt that fails with the access-denied error (Windows error 5) or the sharing
/// violation (Windows error 32) is tried again after waits of 10, 20, 40, 80, 160, 320, 640, and 640 milliseconds:
/// at most nine attempts and 1.91 s of waiting in all. The first successful attempt ends the call. On other
/// systems, and for every other error, the function makes one attempt.
///
/// # Errors
///
/// The `std::fs::rename` error of the last attempt, unchanged.
pub fn rename_staged(staged: &Path, destination: &Path) -> io::Result<()> {
    retry_staged_rename(|| std::fs::rename(staged, destination))
}

/// Return `path` in a form that a Windows path function accepts past 260 characters.
///
/// Most Windows path functions refuse a path longer than 260 characters (`MAX_PATH`) unless the path is an
/// extended-length path: an absolute path with the prefix `\\?\` (`\\?\UNC\` for a network share). `std::fs`
/// adds this prefix itself, but some libraries pass a path to Windows unchanged; `tempfile` does so when it
/// persists a file. Windows does not normalize an extended-length path, so the function first makes `path`
/// absolute and removes `.` and `..` with `std::path::absolute`, as Windows does for an ordinary path.
///
/// Input: any path. Output: on Windows, the absolute extended-length form of `path`; a path that already has a
/// `\\?\` or `\\.\` prefix stays as `std::path::absolute` returns it. On other systems, `path` unchanged.
///
/// # Errors
///
/// The `std::path::absolute` error, for example for an empty path or a failed read of the current folder.
pub fn extended_length_path(path: &Path) -> io::Result<PathBuf> {
    #[cfg(windows)]
    {
        use std::ffi::OsString;
        use std::os::windows::ffi::{OsStrExt, OsStringExt};
        use std::path::{Component, Prefix};

        let absolute = std::path::absolute(path)?;
        let wide: Vec<u16> = absolute.as_os_str().encode_wide().collect();
        let extended = match absolute.components().next() {
            Some(Component::Prefix(prefix)) => match prefix.kind() {
                // `C:\folder` becomes `\\?\C:\folder`.
                Prefix::Disk(_) => [r"\\?\".encode_utf16().collect(), wide].concat(),
                // `\\server\share\folder` becomes `\\?\UNC\server\share\folder`.
                Prefix::UNC(..) => {
                    [r"\\?\UNC".encode_utf16().collect(), wide[1..].to_vec()].concat()
                }
                _ => wide,
            },
            _ => wide,
        };
        Ok(PathBuf::from(OsString::from_wide(&extended)))
    }
    #[cfg(not(windows))]
    {
        Ok(path.to_path_buf())
    }
}

/// Run one rename attempt that publishes staged output, and retry it when Windows refuses it.
///
/// `attempt` makes one complete rename attempt. It runs again for each retry, so it must be able to repeat
/// the attempt (for `NamedTempFile::persist`, keep the file that a failed attempt returns). The function
/// returns the value of the first successful attempt. The retry rule is the one of [`rename_staged`].
///
/// # Errors
///
/// The error of the last attempt, unchanged.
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
