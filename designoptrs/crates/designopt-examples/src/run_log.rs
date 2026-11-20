//! Show the progress records of the libraries on the console and record them in every active run transcript.
//!
//! Behavior: [`RunOptions::start`](crate::RunOptions::start) installs the *run logger* once per process and
//! sets the process threshold to [`RunOptions::log_level`](crate::RunOptions::log_level). Each record at or
//! above the threshold prints one line `LEVEL target: message` to standard output, the stream of `say!`, and
//! the run logger appends the same line to `Console Output.txt` of every active run. A run is active from its
//! start until its [`RunOutput::finish`](crate::RunOutput::finish) or its end. A record below the threshold
//! prints nothing, and the library does not format its message. A run without a folder (`--no-save`) shows
//! the records on the console only.
//!
//! Theory: the library crates write progress records through the `log` crate, which is a *logging facade*:
//! a macro such as `log::info!` hands a record to the one *backend* that the application installed with
//! `log::set_logger`. Without a backend, a record costs a level comparison. The lessons are the application,
//! so this module is their backend. `log` allows one backend per process. When another backend was installed
//! first, the run logger leaves it and its threshold unchanged, and library records then do not reach the
//! transcript. The threshold (`log::set_max_level`) is also process-wide, so the last started run sets it.
//! Each record locks every active transcript before it prints, as `say!` locks its own transcript, so the
//! console order of the lines equals their order in each `Console Output.txt`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use crate::Transcript;

/// The `log` backend of the lessons. It holds no state: the active transcripts live in [`ACTIVE_RUNS`].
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
/// Input: the threshold of the starting run. When another backend was installed first, the function keeps
/// that backend and its threshold, and `level` has no effect.
pub(crate) fn install(level: log::LevelFilter) {
    let installed = *INSTALLED.get_or_init(|| log::set_logger(&RUN_LOGGER).is_ok());
    if installed {
        log::set_max_level(level);
    }
}

/// Add the transcript of a starting run to the active runs, so it receives every later record.
///
/// Input: the shared transcript of the run. The registry keeps a weak reference, so a dropped run
/// leaves the registry without a call.
pub(crate) fn register(transcript: &Arc<Mutex<Transcript>>) {
    ACTIVE_RUNS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Arc::downgrade(transcript));
}
