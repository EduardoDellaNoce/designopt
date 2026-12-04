//! Short retry of a staged rename that Windows refuses, included only by the owning private module.
//! The tests inject the attempt, the Windows flag, and the wait, so they touch no file and do not sleep.

use super::*;

/// A rename that Windows refuses twice with the access-denied error succeeds on the third attempt.
#[test]
fn windows_access_denied_rename_succeeds_after_two_refusals() {
    let mut attempts = 0;
    let mut waits = Vec::new();
    let result = retry_staged_rename_with(
        true,
        |duration| waits.push(duration),
        || {
            // A virus scanner or the search indexer can briefly hold a staged file open.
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

/// A lasting refusal returns the original rename error after the documented bound of 1.91 s of waits.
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
