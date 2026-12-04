//! The `log` backend of the lessons, which [`RunOptions::start`](crate::RunOptions::start) installs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use crate::Transcript;

/// The `log` backend of the lessons. It holds no state: the active transcripts live in [`ACTIVE_RUNS`].
///
/// The library crates write records through the `log` facade: a macro such as `log::info!` hands a record to the
/// one backend that the application installed. A record below the threshold costs a level comparison, and its
/// message is not formatted. Each record locks every active transcript before it prints, as `say!` locks its own
/// transcript, so the console order of the lines equals their order in each `Console Output.txt`.
struct RunLogger;

/// The one run logger of the process, which `log::set_logger` requires as a `'static` reference.
static RUN_LOGGER: RunLogger = RunLogger;

/// The transcripts of the started runs, in start order. A dropped run leaves a dead entry,
/// which the next record removes. Every live run receives every record.
static ACTIVE_RUNS: Mutex<Vec<Weak<Mutex<Transcript>>>> = Mutex::new(Vec::new());

/// Whether the run logger became the backend of this process. Set by the first [`install`] call.
static INSTALLED: OnceLock<bool> = OnceLock::new();

impl log::Log for RunLogger {
    /// Return true when the record level is at or above the process threshold.
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::max_level()
    }

    /// Print one enabled record as `LEVEL target: message` and append the line to every active transcript.
    ///
    /// A failed append behaves as in [`RunOutput::say`](crate::RunOutput::say): it stops the record of that
    /// run, and its `finish` returns the failure. The console line still prints.
    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let line = format!(
            "{} {}: {}\n",
            record.level(),
            record.target(),
            record.args()
        );
        // A thread that panicked while recording leaves usable records, so a poisoned lock is accepted.
        let mut runs = ACTIVE_RUNS.lock().unwrap_or_else(PoisonError::into_inner);
        let mut live = Vec::with_capacity(runs.len());
        runs.retain(|run| match run.upgrade() {
            Some(transcript) => {
                live.push(transcript);
                true
            }
            None => false,
        });
        // Every record takes the transcript locks in start order while it holds the registry lock,
        // and `say!` takes only its own transcript lock, so the locks cannot deadlock.
        let mut transcripts: Vec<_> = live
            .iter()
            .map(|transcript| transcript.lock().unwrap_or_else(PoisonError::into_inner))
            .collect();
        print!("{line}");
        for transcript in &mut transcripts {
            transcript.append(&line);
        }
    }

    /// Do nothing. Standard output flushes its lines itself, and each append writes directly to its file.
    fn flush(&self) {}
}

/// Install the run logger as the backend of this process, once, and set the process threshold to `level`.
///
/// `level` is the threshold of the starting run. When another backend was installed first, the function keeps
/// that backend and its threshold, and `level` has no effect.
pub(crate) fn install(level: log::LevelFilter) {
    let installed = *INSTALLED.get_or_init(|| log::set_logger(&RUN_LOGGER).is_ok());
    if installed {
        log::set_max_level(level);
    }
}

/// Add the transcript of a starting run to the active runs, so it receives every later record.
///
/// The registry keeps a weak reference to the shared transcript, so a dropped run leaves the registry without a
/// call.
pub(crate) fn register(transcript: &Arc<Mutex<Transcript>>) {
    ACTIVE_RUNS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Arc::downgrade(transcript));
}
