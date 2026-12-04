//! ZIP container checks shared by the run archive and workbook readers. See [`ZipLimits`].

use crate::{DesignOptError, Result, invalid, io_error};
use std::collections::BTreeSet;
use std::io::{Cursor, Read};
use zip::ZipArchive;

/// Upper bounds for one ZIP container: its compressed length, its expanded entries, and its entry count.
///
/// Every ZIP reader of this crate (run archives, XLSX, and OpenDocument) checks a container with these bounds
/// and reads it from memory. No entry is extracted onto the filesystem. The reader also rejects:
/// an entry name that starts with `/`, holds `\`, `:` (drive syntax), or NUL, or has an empty, `.`, or `..`
/// component; a duplicate entry name; a symbolic link; and a multi-disk or ZIP64 container.
/// The default byte limits do not need ZIP64 addressing.
///
/// Theory: a ZIP directory declares the expanded length of each entry, so a small file can declare or produce
/// a very large expansion (a *ZIP bomb*). The reader checks the end record and the central directory before the
/// ZIP library allocates its entry table. It then reads each entry with a bound of one byte more than the limit,
/// so an entry that expands beyond its declared length still fails at the limit.
#[derive(Clone, Debug)]
pub struct ZipLimits {
    /// Maximum compressed container length in bytes. Default: 64 MiB.
    pub max_file_bytes: usize,
    /// Maximum expanded length of one entry in bytes. Default: 64 MiB.
    pub max_entry_bytes: usize,
    /// Maximum sum of expanded entry lengths in bytes. Default: 128 MiB.
    pub max_total_bytes: usize,
    /// Maximum count of entries, including directory entries. Default: 256.
    pub max_entries: usize,
}

impl Default for ZipLimits {
    /// Return the default of each field.
    fn default() -> Self {
        Self {
            max_file_bytes: 64 * 1024 * 1024,
            max_entry_bytes: 64 * 1024 * 1024,
            max_total_bytes: 128 * 1024 * 1024,
            max_entries: 256,
        }
    }
}

impl ZipLimits {
    /// Check that the limits are usable.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when a limit is 0, or when a byte limit is `usize::MAX`, because the bounded read needs
    /// one byte more than the limit.
    pub fn validate(&self) -> Result<()> {
        if self.max_file_bytes == 0
            || self.max_entry_bytes == 0
            || self.max_total_bytes == 0
            || self.max_entries == 0
            || self.max_file_bytes == usize::MAX
            || self.max_entry_bytes == usize::MAX
            || self.max_total_bytes == usize::MAX
        {
            return Err(invalid(
                "ZIP limits must be positive and smaller than usize::MAX",
            ));
        }
        Ok(())
    }
}

/// Read at most `limit` bytes from `reader`. A sentinel byte detects an oversized input.
pub(crate) fn read_bounded(reader: impl Read, limit: usize) -> Result<Vec<u8>> {
    read_bounded_into(reader, limit, Vec::new())
}

/// Read at most `limit` bytes like `read_bounded`, with storage for `expected` bytes reserved first.
/// A correct `expected` length avoids repeated buffer growth. The bytes and errors do not change.
pub(crate) fn read_bounded_expected(
    reader: impl Read,
    limit: usize,
    expected: usize,
) -> Result<Vec<u8>> {
    read_bounded_into(reader, limit, Vec::with_capacity(expected.min(limit)))
}

/// Append at most `limit` bytes from `reader` to the empty buffer `bytes` and return the buffer.
fn read_bounded_into(reader: impl Read, limit: usize, mut bytes: Vec<u8>) -> Result<Vec<u8>> {
    let sentinel = limit
        .checked_add(1)
        .ok_or_else(|| invalid("byte limit is too large"))?;
    reader
        .take(sentinel as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| io_error("read bounded input", e))?;
    if bytes.len() > limit {
        return Err(invalid("input exceeds its byte limit"));
    }
    Ok(bytes)
}

/// Reject an absolute path, traversal, Windows drive syntax, and ambiguous separators in an entry name.
/// A directory name may end in one slash.
pub(crate) fn validate_name(name: &str) -> Result<()> {
    let trimmed = name.strip_suffix('/').unwrap_or(name);
    if trimmed.is_empty()
        || name.starts_with('/')
        || name.contains(['\\', ':', '\0'])
        || trimmed
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(invalid(format!("unsafe ZIP entry name: {name:?}")));
    }
    Ok(())
}

/// Check ZIP structure and expanded lengths without extracting files.
/// The returned archive reads the same bounded bytes that were checked.
pub(crate) fn checked_zip<'a>(
    bytes: &'a [u8],
    limits: &ZipLimits,
) -> Result<ZipArchive<Cursor<&'a [u8]>>> {
    limits.validate()?;
    if bytes.len() > limits.max_file_bytes {
        return Err(invalid("compressed ZIP exceeds its byte limit"));
    }
    check_directory_bounds(bytes, limits)?;
    let mut archive = ZipArchive::new(Cursor::new(bytes)).map_err(|e| io_error("open ZIP", e))?;
    if archive.len() > limits.max_entries {
        return Err(invalid("ZIP entry count exceeds its limit"));
    }
    let mut names = BTreeSet::new();
    let mut total = 0usize;
    for index in 0..archive.len() {
        let entry = archive
            .by_index(index)
            .map_err(|e| io_error("read ZIP entry", e))?;
        let name = entry
            .name()
            .map_err(|e| io_error("decode ZIP entry name", e))?;
        validate_name(&name)?;
        if !names.insert(name.into_owned()) {
            return Err(invalid("duplicate ZIP entry name"));
        }
        if entry
            .unix_mode()
            .is_some_and(|mode| mode & 0o170000 == 0o120000)
        {
            return Err(invalid("ZIP symbolic links are not accepted"));
        }
        let length = usize::try_from(entry.size())
            .map_err(|_| invalid("ZIP entry length exceeds addressable memory"))?;
        if length > limits.max_entry_bytes {
            return Err(invalid("expanded ZIP entry exceeds its byte limit"));
        }
        total = total
            .checked_add(length)
            .ok_or_else(|| invalid("ZIP expanded length overflow"))?;
        if total > limits.max_total_bytes {
            return Err(invalid("expanded ZIP total exceeds its byte limit"));
        }
    }
    Ok(archive)
}

/// Message of `check_directory_bounds` for input shorter than a ZIP end record.
const END_RECORD_MISSING: &str = "ZIP end record is missing";
/// Message of `check_directory_bounds` for input without a valid ZIP end record.
const END_RECORD_INVALID: &str = "ZIP end record is invalid";
/// Message of `check_directory_bounds` for a central directory outside the input.
const DIRECTORY_OUTSIDE: &str = "ZIP directory lies outside its container";

/// Return whether `error` of `checked_zip`, `read_bounded`, or a ZIP entry read means that the bytes are not a
/// readable ZIP archive, as opposed to a limit or safety rule.
///
/// Input: an error of those functions. Output: true for every `Io` error (the ZIP library could not open or
/// inflate the data) and for the three structural messages of `check_directory_bounds` (end record missing or
/// invalid, central directory outside the input). False for every limit, entry-name, duplicate-name, link, and
/// ZIP64 rule, whose own messages are more precise.
pub(crate) fn is_unreadable_archive(error: &DesignOptError) -> bool {
    match error {
        DesignOptError::Io(_) => true,
        DesignOptError::InvalidInput(message) => {
            [END_RECORD_MISSING, END_RECORD_INVALID, DIRECTORY_OUTSIDE].contains(&message.as_str())
        }
        _ => false,
    }
}

/// Bound the ZIP end record before the ZIP library allocates its central-directory table.
/// Accept single-disk, non-ZIP64 containers only.
fn check_directory_bounds(bytes: &[u8], limits: &ZipLimits) -> Result<()> {
    if bytes.len() < 22 {
        return Err(invalid(END_RECORD_MISSING));
    }
    let first = bytes.len().saturating_sub(22 + 65_535);
    let mut record = None;
    for index in (first..=bytes.len() - 22).rev() {
        if bytes[index..index + 4] != [0x50, 0x4b, 0x05, 0x06] {
            continue;
        }
        let length = u16::from_le_bytes([bytes[index + 20], bytes[index + 21]]) as usize;
        if index + 22 + length == bytes.len() {
            record = Some(&bytes[index..index + 22]);
            break;
        }
    }
    let record = record.ok_or_else(|| invalid(END_RECORD_INVALID))?;
    let read_u16 = |offset: usize| u16::from_le_bytes([record[offset], record[offset + 1]]);
    let read_u32 = |offset: usize| {
        u32::from_le_bytes(
            record[offset..offset + 4]
                .try_into()
                .expect("four-byte end record field"),
        )
    };
    let entries = read_u16(10);
    if read_u16(4) != 0
        || read_u16(6) != 0
        || read_u16(8) != entries
        || entries == u16::MAX
        || read_u32(12) == u32::MAX
        || read_u32(16) == u32::MAX
    {
        return Err(invalid("multi-disk and ZIP64 containers are not accepted"));
    }
    if entries as usize > limits.max_entries {
        return Err(invalid("ZIP entry count exceeds its limit"));
    }
    let offset = read_u32(16) as usize;
    let length = read_u32(12) as usize;
    if offset
        .checked_add(length)
        .is_none_or(|end| end > bytes.len())
    {
        return Err(invalid(DIRECTORY_OUTSIDE));
    }
    Ok(())
}
