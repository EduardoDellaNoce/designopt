// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Staged numerical exports with bounded backups and handled-failure rollback.

use crate::{Result, invalid, io_error};
use std::{
    collections::BTreeSet,
    fs,
    io::Read,
    path::{Path, PathBuf},
};
use tempfile::{Builder, TempPath};

/// Bounds on a batch of staged output files and its existing-file backups.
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
    /// Allow 256 outputs and 128 MiB each for output and backup totals.
    fn default() -> Self {
        Self {
            max_files: 256,
            max_output_bytes: 128 * 1024 * 1024,
            max_backup_bytes: 128 * 1024 * 1024,
        }
    }
}

/// Write complete files beside their destinations, then publish them as one recoverable batch.
/// `write` receives temporary paths in destination order, with each destination's extension.
/// A callback error leaves destination bytes untouched. A handled replacement error rolls back prior replacements.
/// Symbolic links and nonregular files are rejected. Parents are created; callers control paths and concurrent writers.
/// Backups and completed output bytes obey `limits`. Empty destination batches are valid.
/// This is not a crash transaction or a lock. Readers can observe intermediate replacements.
/// Cleanup failures are reported. Failed rollback retains named backup paths for manual recovery.
/// Each replacement and each rollback rename goes through [`designopt_core::rename_staged`], which retries a rename
/// that Windows refuses for up to 1.91 s, for example while a virus scanner holds a staged file open.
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

/// Stage outputs with an injected single-file replacement operation for controlled failure handling.
/// Inputs, limits, and results match `staged_output_files`. The replacer must atomically replace one file.
/// Rollback always uses native filesystem replacement through [`designopt_core::rename_staged`], independently of
/// the injected operation.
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
