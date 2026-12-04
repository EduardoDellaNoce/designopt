// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Staged output files: write several files as one batch, and restore the earlier files when the batch fails.
//!
//! Staging writes each output to a temporary file beside its destination, then renames the complete files onto
//! the destinations. A rename within one folder replaces a file in one step, so a reader sees either the old or
//! the new file, never a partial one. Before the renames, the batch copies each existing destination to a
//! backup. When a rename fails, the batch restores the earlier state in reverse order (*rollback*): it renames
//! each backup back, and it removes each new file that had no earlier file.
//!
//! Limits: the batch is not a crash transaction or a lock. A crash during the renames can leave some files
//! replaced, and a concurrent reader can see some files replaced and others not. The caller controls the paths
//! and any concurrent writer.

use crate::{Result, invalid, io_error};
use std::{
    collections::BTreeSet,
    fs,
    io::Read,
    path::{Path, PathBuf},
};
use tempfile::{Builder, TempPath};

/// Bounds on one batch of staged output files and on the backups of the existing files. Every bound must be
/// positive.
#[derive(Clone, Debug)]
pub struct OutputLimits {
    /// Maximum distinct destinations. Default: 256.
    pub max_files: usize,
    /// Maximum total completed output bytes. Default: 128 MiB.
    pub max_output_bytes: u64,
    /// Maximum total existing-file backup bytes. Default: 128 MiB.
    pub max_backup_bytes: u64,
}

impl Default for OutputLimits {
    /// Return the default of each field.
    fn default() -> Self {
        Self {
            max_files: 256,
            max_output_bytes: 128 * 1024 * 1024,
            max_backup_bytes: 128 * 1024 * 1024,
        }
    }
}

/// Write a batch of output files through staging, and roll back on a failed replacement.
///
/// `write` receives one temporary path per destination, in destination order, each with the extension of its
/// destination, so a writer that selects the format from the suffix works. It writes the complete files and
/// returns a value, which this function returns after every destination is replaced. The missing parent
/// folders of the destinations are created. An empty batch is valid. Each rename goes through
/// [`designopt_core::rename_staged`], which retries a rename that Windows refuses for a short time, for example
/// while a virus scanner holds a staged file open.
///
/// # Errors
///
/// - `InvalidInput` for a limit of 0, more destinations than `max_files`, a destination without a file name,
///   two destinations that name one file (ignoring letter case on Windows), or a destination that is a symbolic
///   link or another nonregular file. `Io` when a parent folder cannot be created or resolved.
/// - The error of `write`. The destinations are then unchanged.
/// - `InvalidInput` when the staged files exceed `max_output_bytes`, the existing destinations exceed
///   `max_backup_bytes`, or a staged file or a destination is not a regular file after `write` returns. The
///   destinations are then unchanged.
/// - `Io` for a failed replacement, after the rollback. A backup that the rollback cannot restore stays on disk,
///   and the message names its path for manual recovery.
/// - `Io` when a temporary or backup file cannot be created, copied, or removed. A removal failure also reports
///   the earlier result.
pub fn staged_output_files<T>(
    destinations: &[PathBuf],
    limits: &OutputLimits,
    write: impl FnOnce(&[PathBuf]) -> Result<T>,
) -> Result<T> {
    staged_output_files_with_replacer(destinations, limits, write, |source, destination| {
        designopt_core::rename_staged(source, destination)
            .map_err(|e| io_error("replace output", e))
    })
}

/// Run [`staged_output_files`] with a caller-supplied operation that replaces one destination.
///
/// `replace(staged, destination)` must replace `destination` with `staged` in one step. It lets a test inject a
/// failure. The rollback always uses [`designopt_core::rename_staged`], not `replace`. Inputs, output, and errors
/// are those of [`staged_output_files`].
pub fn staged_output_files_with_replacer<T>(
    destinations: &[PathBuf],
    limits: &OutputLimits,
    write: impl FnOnce(&[PathBuf]) -> Result<T>,
    mut replace: impl FnMut(&Path, &Path) -> Result<()>,
) -> Result<T> {
    if limits.max_files == 0
        || limits.max_backup_bytes == 0
        || limits.max_output_bytes == 0
        || destinations.len() > limits.max_files
    {
        return Err(invalid(
            "output limits are invalid or destination count exceeds limit",
        ));
    }
    let mut outputs = Vec::new();
    let mut identities = BTreeSet::new();
    for path in destinations {
        regular_or_absent(path)?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|e| io_error("create output parent", e))?;
        let parent = fs::canonicalize(parent).map_err(|e| io_error("resolve output parent", e))?;
        let target = parent.join(
            path.file_name()
                .ok_or_else(|| invalid("output path needs a filename"))?,
        );
        let identity = if cfg!(windows) {
            target.to_string_lossy().to_lowercase()
        } else {
            target.to_string_lossy().into_owned()
        };
        if !identities.insert(identity) {
            return Err(invalid("output destinations must be distinct"));
        }
        outputs.push(target);
    }
    let mut staged = Vec::new();
    let mut backups = Vec::<Option<TempPath>>::new();
    for path in &outputs {
        staged.push(temporary_sibling(path, false)?);
    }
    let paths: Vec<_> = staged.iter().map(|p| p.to_path_buf()).collect();
    let result = (|| {
        let value = write(&paths)?;
        let mut output_bytes = 0u64;
        let mut backup_bytes = 0u64;
        for (target, temporary) in outputs.iter().zip(&staged) {
            regular_or_absent(target)?;
            let metadata = fs::symlink_metadata(temporary)
                .map_err(|e| io_error("inspect staged output", e))?;
            if !metadata.file_type().is_file() {
                return Err(invalid("staged output must remain a regular file"));
            }
            output_bytes = output_bytes
                .checked_add(metadata.len())
                .ok_or_else(|| invalid("output byte total overflow"))?;
            if output_bytes > limits.max_output_bytes {
                return Err(invalid("staged outputs exceed total byte limit"));
            }
            if target.exists() {
                let backup = temporary_sibling(target, true)?;
                let source =
                    fs::File::open(target).map_err(|e| io_error("open output backup source", e))?;
                let mut destination =
                    fs::File::create(&backup).map_err(|e| io_error("open output backup", e))?;
                let remaining = limits.max_backup_bytes - backup_bytes;
                let copied = std::io::copy(
                    &mut source.take(remaining.saturating_add(1)),
                    &mut destination,
                )
                .map_err(|e| io_error("copy output backup", e))?;
                if copied > remaining {
                    return Err(invalid("output backups exceed total byte limit"));
                }
                backup_bytes += copied;
                backups.push(Some(backup));
            } else {
                backups.push(None);
            }
        }
        for (i, (temporary, target)) in staged.iter().zip(&outputs).enumerate() {
            if let Err(failure) = replace(temporary, target) {
                let mut recovery = Vec::new();
                for j in (0..=i).rev() {
                    let restore = if let Some(backup) = &backups[j] {
                        designopt_core::rename_staged(backup, &outputs[j])
                    } else {
                        match fs::remove_file(&outputs[j]) {
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                            result => result,
                        }
                    };
                    if let Err(error) = restore {
                        let retained = backups[j].take().map(|mut p| {
                            let name = p.to_path_buf();
                            // A Windows attribute failure must not remove the last recovery copy.
                            p.disable_cleanup(true);
                            let _ = p.keep();
                            name
                        });
                        recovery.push(format!(
                            "restore {}: {error}; retained backup {retained:?}",
                            outputs[j].display()
                        ));
                    }
                }
                return Err(io_error(
                    "publish staged outputs",
                    format!("{failure}; rollback failures: {}", recovery.join("; ")),
                ));
            }
        }
        Ok(value)
    })();
    let mut cleanup = Vec::new();
    for path in staged.into_iter().chain(backups.into_iter().flatten()) {
        // Successful renames consume the file at a temporary path.
        if path.exists() {
            let name = path.to_path_buf();
            if let Err(error) = path.close() {
                cleanup.push(format!("{}: {error}", name.display()));
            }
        }
    }
    if cleanup.is_empty() {
        result
    } else {
        Err(io_error(
            "clean staged outputs",
            format!("{}; prior error: {:?}", cleanup.join("; "), result.err()),
        ))
    }
}

/// Reject existing links and nonregular destinations. Missing files are accepted.
fn regular_or_absent(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if !meta.file_type().is_file() => Err(invalid(
            "output destination must be a regular file or absent",
        )),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_error("inspect output destination", e)),
    }
}

/// Create a uniquely named temporary sibling. Preserve extensions for format-sensitive writers.
fn temporary_sibling(destination: &Path, backup: bool) -> Result<TempPath> {
    let suffix: String = if backup {
        ".backup".into()
    } else {
        destination
            .extension()
            .map(|v| format!(".{}", v.to_string_lossy()))
            .unwrap_or_default()
    };
    Builder::new()
        .prefix(".designopt-")
        .suffix(&suffix)
        .tempfile_in(destination.parent().unwrap_or_else(|| Path::new(".")))
        .map(|f| f.into_temp_path())
        .map_err(|e| io_error("create temporary output sibling", e))
}
