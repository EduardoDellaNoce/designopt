//! Short retry of a staged rename that Windows refuses. Included only by the owning private module.
//!
//! The tests supply the rename attempt, the Windows flag, and the wait, so they touch no file, do not sleep,
//! and run the same way on every system.

use super::*;

/// A rename that Windows refuses twice with the access-denied error succeeds on the third attempt.
///
/// Fixture: an attempt that returns `io::Error::from_raw_os_error(5)` twice and then `Ok(7)`.
/// The call must return `Ok(7)` after three attempts and two positive waits.
///
/// Regression: a virus scanner or the search indexer that briefly holds a staged file open must not make a
/// figure, archive, or export publication fail on Windows.
#[test]
fn windows_access_denied_rename_succeeds_after_two_refusals() {
    let mut attempts = 0;
    let mut waits = Vec::new();
    let result = retry_staged_rename_with(
        true,
        |duration| waits.push(duration),
        || {
            attempts += 1;
            if attempts <= 2 {
                Err(io::Error::from_raw_os_error(ERROR_ACCESS_DENIED))
            } else {
                Ok(7)
            }
        },
    );
    assert_eq!(result.unwrap(), 7);
    assert_eq!(attempts, 3);
    assert_eq!(waits.len(), 2);
    assert!(waits.iter().all(|duration| !duration.is_zero()));
}

/// A lasting refusal returns the error of the rename after the documented bound of 1.91 s of waits.
///
/// Fixture: an attempt that always returns `io::Error::from_raw_os_error(5)`.
/// The returned error must be that access-denied error, it must come after waits of 1910 ms in all, and the
/// last attempt must follow the last wait.
///
/// Regression: a lasting refusal must not stall the caller, and the retry must not hide or replace the error
/// that a single rename gives.
#[test]
fn lasting_windows_refusal_returns_the_original_error_after_the_bound() {
    let mut attempts = 0;
    let mut waits = Vec::new();
    let result: io::Result<()> = retry_staged_rename_with(
        true,
        |duration| waits.push(duration),
        || {
            attempts += 1;
            Err(io::Error::from_raw_os_error(ERROR_ACCESS_DENIED))
        },
    );
    let error = result.unwrap_err();
    assert_eq!(error.raw_os_error(), Some(ERROR_ACCESS_DENIED));
    assert_eq!(waits.iter().sum::<Duration>(), Duration::from_millis(1910));
    assert_eq!(attempts, waits.len() + 1);
}
