//! Run folders, figure index pages, and the default viewer for programs that save SVG figures.
//!
//! A program that saves its results calls [`create_run_folder`] once and writes its figures into
//! the new folder. [`write_gallery_index`] then writes `index.html`, which shows every SVG and GIF
//! file below the run folder and plays each frame sequence of [`crate::animation`] with a slider.
//! [`open_in_default_viewer`] starts the default program for a file and returns without waiting.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{DesignOptError, Result, escape};

/// Name of the figure index page that [`write_gallery_index`] writes into a folder.
pub const GALLERY_INDEX_FILE: &str = "index.html";

/// Create a new run folder `PARENT/NAME/YYYY-MM-DD_HH-MM-SS` for the current time.
///
/// The time is Coordinated Universal Time (UTC), because the standard library cannot read the local
/// time zone. Inputs: `parent` is the results folder, for example `RESULTS`. `name` is one portable
/// folder name, usually the program name. Output: the absolute path of the new, empty run folder.
/// Two runs in the same second get separate folders; [`create_run_folder_at`] gives the rules.
///
/// # Errors
///
/// The errors of [`create_run_folder_at`].
pub fn create_run_folder(parent: impl AsRef<Path>, name: &str) -> Result<PathBuf> {
    create_run_folder_at(parent, name, SystemTime::now())
}

/// Create a new run folder `PARENT/NAME/YYYY-MM-DD_HH-MM-SS` for a supplied time.
///
/// Inputs: `parent` is the results folder; a relative parent starts at the current folder, and
/// missing folders are created. `name` is one portable folder name. `time` sets the timestamp, in
/// UTC, with whole seconds. Output: the absolute path of the new, empty run folder.
///
/// Folder creation is one operating-system call that fails when the folder exists. The function then
/// tries the suffixes `_001`, `_002`, and so on. Thus concurrent callers never receive the same folder.
/// The parent can contain links. The `NAME` level must be a real folder, not a symbolic link or a
/// Windows junction (a folder redirection), so every created folder stays inside the parent.
///
/// # Errors
///
/// - `InvalidInput` when `name` is empty, `.`, `..`, or contains one of `< > : " | ? * / \`, when
///   `time` is before 1970-01-01 UTC, or when the `NAME` level is a link.
/// - `Io` when a folder cannot be created.
pub fn create_run_folder_at(
    parent: impl AsRef<Path>,
    name: &str,
    time: SystemTime,
) -> Result<PathBuf> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains(['<', '>', ':', '"', '|', '?', '*', '/', '\\'])
    {
        return Err(DesignOptError::InvalidInput(format!(
            "run folder name {name:?} must be one portable folder name without path traversal"
        )));
    }
    let timestamp = utc_timestamp(time)?;
    // An absolute path keeps the printed folder usable after a change of the current folder.
    // `absolute` does not resolve links, so Windows paths keep their ordinary form.
    let parent = std::path::absolute(parent.as_ref())
        .map_err(|error| io_error("locate", parent.as_ref(), error))?;
    fs::create_dir_all(&parent).map_err(|error| io_error("create", &parent, error))?;
    let level = parent.join(name);
    // `symlink_metadata` does not follow links. On Windows, a junction also reports a link.
    if fs::symlink_metadata(&level).is_ok_and(|metadata| metadata.file_type().is_symlink()) {
        return Err(DesignOptError::InvalidInput(format!(
            "run folder level {} is a link; use a results folder without links",
            level.display()
        )));
    }
    match fs::create_dir(&level) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(io_error("create", &level, error)),
    }
    let base = level.join(&timestamp);
    let mut candidate = base.clone();
    let mut index = 1_u32;
    loop {
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                candidate = level.join(format!("{timestamp}_{index:03}"));
                index += 1;
            }
            Err(error) => return Err(io_error("create", &candidate, error)),
        }
    }
}

/// Format a time as `YYYY-MM-DD_HH-MM-SS` in UTC. Times before 1970-01-01 return an input error.
///
/// The conversion counts whole days since 1970-01-01 and converts the day count to a calendar date.
/// The date step starts each year on March 1, so the leap day is the last day of a year.
/// Leap years then follow from whole 400-year eras of 146,097 days and the 4/100/400 year rules.
/// This method is the days-to-civil algorithm of Howard Hinnant. Leap seconds are not counted,
/// which is the convention of the system clock.
fn utc_timestamp(time: SystemTime) -> Result<String> {
    let seconds = time
        .duration_since(UNIX_EPOCH)
        .map_err(|_| {
            DesignOptError::InvalidInput(
                "run folder times must not be before 1970-01-01 UTC".into(),
            )
        })?
        .as_secs();
    let (days, second_of_day) = (seconds / 86_400, seconds % 86_400);
    // Shift the day count so day zero is 0000-03-01.
    let shifted = days + 719_468;
    let era = shifted / 146_097;
    let day_of_era = shifted % 146_097; // 0 to 146,096
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365; // 0 to 399
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100); // 0 to 365
    let month_from_march = (5 * day_of_year + 2) / 153; // 0 = March, 11 = February
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let month = if month_from_march < 10 {
        month_from_march + 3
    } else {
        month_from_march - 9
    };
    let year = era * 400 + year_of_era + u64::from(month <= 2);
    Ok(format!(
        "{year:04}-{month:02}-{day:02}_{:02}-{:02}-{:02}",
        second_of_day / 3_600,
        second_of_day / 60 % 60,
        second_of_day % 60
    ))
}

/// Figures of one folder below the indexed folder.
enum Section {
    /// SVG and GIF files of one folder.
    Files {
        /// Folder components below the indexed folder. Empty for the indexed folder itself.
        folder: Vec<String>,
        /// SVG and GIF file names in this folder, in sorted order.
        files: Vec<String>,
    },
    /// A frame-sequence folder, shown as one animated figure.
    Sequence {
        /// Folder components below the indexed folder. Empty for the indexed folder itself.
        folder: Vec<String>,
        /// The checked manifest of the folder.
        manifest: crate::animation::FrameManifest,
    },
}

impl Section {
    /// Return the folder components of the section.
    fn folder(&self) -> &[String] {
        match self {
            Self::Files { folder, .. } | Self::Sequence { folder, .. } => folder,
        }
    }
}

/// Write `index.html` into `folder`, with every SVG and GIF file and every frame sequence below
/// `folder`, when at least one exists.
///
/// Inputs: `folder` is an existing folder, usually a run folder. `title` is plain text for the page
/// heading and the browser tab; the function escapes it.
/// Output: `Some(path)` of the written `index.html`, or `None` when no SVG file, no GIF file, and no
/// frame sequence exists below `folder`. `None` writes no file. An existing `index.html` is replaced.
///
/// The page shows each figure and links to its file. Links are relative, so the page keeps working
/// after the folder moves. Files of `folder` come first, then each subfolder in sorted order.
/// The search follows no links. A file is an SVG or GIF file when its extension is `svg` or `gif`
/// in any letter case.
///
/// A folder (or `folder` itself) that holds [`crate::animation::FRAME_MANIFEST_FILE`] is a frame
/// sequence of [`crate::animation::write_frame_sequence`]. The page shows it as one figure: its
/// heading (the manifest title, or the relative folder path), the image of the initial frame, a
/// range slider labeled with the slider label, the text "{label} {p} of {n}" (one-based position),
/// and buttons to step backward, play or pause, and step forward. Manual changes pause playback.
/// Play advances at the manifest frame rate and stops at the last frame. Replay starts again.
/// The slider also moves with the arrow keys. An inline script drives the slider; the page loads
/// no external resource. A `<noscript>` note says that the frames are the SVG files of the folder.
/// The frames of a sequence folder are not listed again, and its subfolders are not searched.
/// The page uses the light or dark colors of the viewer's system setting.
///
/// # Errors
///
/// - `InvalidInput` when a file or a folder below `folder` has a name that is not valid Unicode,
///   because the page cannot link it, or when a manifest is unreadable, invalid, or names a missing
///   file. The error names the manifest path.
/// - `Io` when reading or writing fails.
pub fn write_gallery_index(folder: impl AsRef<Path>, title: &str) -> Result<Option<PathBuf>> {
    let folder = folder.as_ref();
    let mut sections = Vec::new();
    collect_figures(folder, &[], &mut sections)?;
    if sections.is_empty() {
        return Ok(None);
    }
    let (mut svg_count, mut gif_count, mut sequences) = (0usize, 0usize, 0usize);
    for section in &sections {
        match section {
            Section::Files { files, .. } => {
                for file in files {
                    if is_extension(file, "gif") {
                        gif_count += 1;
                    } else {
                        svg_count += 1;
                    }
                }
            }
            Section::Sequence { .. } => sequences += 1,
        }
    }
    let title = escape(title);
    let mut page = format!(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{title}</title>\n<style>\n\
:root {{ color-scheme: light dark; --bg:#ffffff; --fg:#1d1f23; --muted:#5b616e; --line:#d7dae0; --accent:#2a62c9; }}\n\
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16181d; --fg:#e4e6eb; --muted:#9aa1ad; --line:#30343c; --accent:#7aa7ff; }} }}\n\
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0; }}\n\
main {{ max-width:1200px; margin:0 auto; padding:16px; }}\n\
a {{ color:var(--accent); }}\n\
nav {{ border:1px solid var(--line); border-radius:8px; padding:8px 16px; }}\n\
h2 {{ border-bottom:1px solid var(--line); padding-bottom:4px; margin-top:32px; overflow-wrap:anywhere; }}\n\
figure {{ margin:0 0 24px; border:1px solid var(--line); border-radius:8px; padding:8px; }}\n\
figure img {{ display:block; max-width:100%; height:auto; }}\n\
figcaption {{ color:var(--muted); font-size:13px; margin-top:4px; overflow-wrap:anywhere; }}\n\
{CONTROL_STYLE}\n\
.muted {{ color:var(--muted); }}\n\
</style></head><body><main>\n<h1>{title}</h1>\n\
<p class=\"muted\">{svg_count} SVG file(s), {gif_count} GIF file(s), and {sequences} frame sequence(s) below this folder. Select a figure to open its file.</p>\n"
    );
    if sections.len() > 1 {
        page.push_str("<nav><b>Folders</b>:");
        for (number, section) in sections.iter().enumerate() {
            let separator = if number == 0 { " " } else { " &middot; " };
            let _ = write!(
                page,
                "{separator}<a href=\"#folder-{number}\">{}</a>",
                folder_label(section)
            );
        }
        page.push_str("</nav>\n");
    }
    for (number, section) in sections.iter().enumerate() {
        match section {
            Section::Files { folder, files } => {
                let _ = writeln!(
                    page,
                    "<section id=\"folder-{number}\"><h2>{}</h2>",
                    folder_label(section)
                );
                for file in files {
                    let (link, shown) = relative_link(folder, file);
                    let _ = writeln!(
                        page,
                        "<figure><a href=\"{link}\"><img src=\"{link}\" alt=\"{shown}\" loading=\"lazy\"></a>\
<figcaption><a href=\"{link}\">{shown}</a></figcaption></figure>"
                    );
                }
            }
            Section::Sequence { folder, manifest } => {
                write_sequence(&mut page, number, section, folder, manifest);
            }
        }
        page.push_str("</section>\n");
    }
    if sequences > 0 {
        page.push_str(SEQUENCE_SCRIPT);
    }
    page.push_str("</main></body></html>\n");
    let path = folder.join(GALLERY_INDEX_FILE);
    fs::write(&path, page).map_err(|error| io_error("write", &path, error))?;
    Ok(Some(path))
}

const CONTROL_STYLE: &str = r"
.controls { display:grid; grid-template-columns:auto minmax(80px,1fr) auto; gap:16px; align-items:center;
  margin:12px 4px 4px; font-variant-numeric:tabular-nums; }
.transport { display:flex; gap:6px; }
.transport button { display:grid; place-items:center; width:40px; height:40px; border-radius:8px;
  background:var(--bg); color:var(--fg); border:1px solid var(--muted);
  cursor:pointer; font:600 15px system-ui, sans-serif; }
.transport .play { background:var(--accent); color:var(--bg); border-color:transparent; }
.transport button:disabled { opacity:0.48; border-color:var(--muted); cursor:default; }
.transport button:enabled:hover { box-shadow:0 0 0 2px var(--bg), 0 0 0 4px var(--accent); }
.transport button:active:enabled { transform:translateY(1px); }
.controls :focus-visible { outline:3px solid var(--accent); outline-offset:3px; }
.controls input { appearance:none; width:100%; min-width:0; height:40px; margin:0; cursor:pointer;
  background:linear-gradient(to right, var(--accent) var(--progress), var(--rail) var(--progress))
    center / calc(100% - 18px) 6px no-repeat; --rail:#8290a4; }
.controls input::-webkit-slider-thumb { appearance:none; background:var(--accent); width:18px; height:18px;
  border:2px solid var(--bg); border-radius:50%; }
.controls input::-moz-range-thumb { background:var(--accent); width:14px; height:14px;
  border:2px solid var(--bg); border-radius:50%; }
@media (forced-colors:active) { .controls input { appearance:auto; } }
.controls output { overflow-wrap:anywhere; font-size:16px; max-width:32vw; min-width:min(32vw, var(--count-width)); }
@media (max-width:480px) {
  .controls { grid-template-columns:auto minmax(0,1fr); gap:4px 12px; }
  .controls output { max-width:none; min-width:0; text-align:right; font-size:15px; }
  .controls input { grid-column:1 / -1; grid-row:2; }
}
";

/// Append the section heading and the slider figure of one frame sequence to `page`.
fn write_sequence(
    page: &mut String,
    number: usize,
    section: &Section,
    folder: &[String],
    manifest: &crate::animation::FrameManifest,
) {
    let heading = if manifest.title.is_empty() {
        folder_label(section)
    } else {
        escape(&manifest.title)
    };
    let _ = writeln!(page, "<section id=\"folder-{number}\"><h2>{heading}</h2>");
    let links: Vec<String> = manifest
        .frames
        .iter()
        .map(|frame| relative_link(folder, &frame.file).0)
        .collect();
    let count = links.len();
    let position = manifest.initial_position + 1;
    let initial = &links[manifest.initial_position];
    let label = escape(&manifest.slider_label);
    let (folder_link, folder_shown) = if folder.is_empty() {
        (".".to_string(), "this folder".to_string())
    } else {
        (
            folder
                .iter()
                .map(|part| percent_encode(part))
                .collect::<Vec<_>>()
                .join("/"),
            escape(&folder.join("/")),
        )
    };
    let _ = writeln!(
        page,
        "<figure class=\"sequence\" data-files=\"{}\" data-fps=\"{}\" data-label=\"{label}\">\
<a href=\"{initial}\"><img src=\"{initial}\" alt=\"{heading}\"></a>\
<div class=\"controls\">\
<div class=\"transport\">\
<button type=\"button\" class=\"previous\" aria-label=\"Previous frame\" title=\"Previous frame\">\
<svg aria-hidden=\"true\" width=\"18\" height=\"18\" viewBox=\"0 0 18 18\" fill=\"currentColor\"><path d=\"M2 2h2v14H2zM16 2v14L5 9z\"/></svg></button>\
<button type=\"button\" class=\"play\" aria-label=\"Play\" title=\"Play\">\
<svg aria-hidden=\"true\" width=\"18\" height=\"18\" viewBox=\"0 0 18 18\" fill=\"currentColor\"><path d=\"M3 1v16l13-8z\"/></svg></button>\
<button type=\"button\" class=\"next\" aria-label=\"Next frame\" title=\"Next frame\">\
<svg aria-hidden=\"true\" width=\"18\" height=\"18\" viewBox=\"0 0 18 18\" fill=\"currentColor\"><path d=\"M14 2h2v14h-2zM2 2v14l11-7z\"/></svg></button></div>\
<input type=\"range\" aria-label=\"{label}\" min=\"1\" max=\"{count}\" step=\"1\" value=\"{position}\">\
<output>{label} {position} of {count}</output></div>\
<noscript><p class=\"muted\">The slider needs JavaScript. The frames are the SVG files of <a href=\"{folder_link}\">{folder_shown}</a>.</p></noscript>\
<figcaption><a href=\"{folder_link}\">{folder_shown}</a>: {count} of {} frames, {} frames per second</figcaption></figure>",
        links.join(" "),
        manifest.frames_per_second,
        manifest.frame_count,
        manifest.frames_per_second,
    );
}

/// Inline script of the frame-sequence figures: the slider shows one frame, and the button plays
/// the frames at the frame rate of the sequence and stops at the last frame.
const SEQUENCE_SCRIPT: &str = r#"<script>
document.querySelectorAll("figure.sequence").forEach(function (figure) {
  var files = figure.dataset.files.split(" ");
  var image = figure.querySelector("img"), link = figure.querySelector("a");
  var range = figure.querySelector("input"), text = figure.querySelector("output");
  var previous = figure.querySelector(".previous"), button = figure.querySelector(".play");
  var next = figure.querySelector(".next");
  var label = figure.dataset.label, delay = 1000 / Number(figure.dataset.fps), timer = null;
  function show(position) {
    previous.disabled = position === 1;
    next.disabled = position === files.length;
    range.value = String(position);
    var progress = (position - 1) / Math.max(1, files.length - 1);
    range.style.setProperty("--progress", (100 * progress) + "%");
    image.src = files[position - 1];
    link.href = files[position - 1];
    text.textContent = label + " " + position + " of " + files.length;
    updatePlayButton();
  }
  function updatePlayButton() {
    var action = timer !== null ? "Pause" : next.disabled && files.length > 1 ? "Replay" : "Play";
    if (button.title === action) { return; }
    button.title = action;
    button.setAttribute("aria-label", action);
    var icons = {
      Play: "M3 1v16l13-8z",
      Pause: "M3 2h4v14H3zM11 2h4v14h-4z",
      Replay: "M16 1v7H9l2.8-2.8a4.8 4.8 0 1 0 1.8 5h2.5a7.2 7.2 0 1 1-2.6-6.7z"
    };
    button.querySelector("path").setAttribute("d", icons[action]);
  }
  function stop() {
    if (timer !== null) { clearInterval(timer); timer = null; }
    updatePlayButton();
  }
  button.disabled = range.disabled = files.length === 1;
  // Reserve space for the largest count so the track stays still during playback.
  text.style.setProperty("--count-width", (label.length + 2 * String(files.length).length + 3) + "ch");
  show(Number(range.defaultValue));
  previous.addEventListener("click", function () { stop(); show(Number(range.value) - 1); });
  next.addEventListener("click", function () { stop(); show(Number(range.value) + 1); });
  range.addEventListener("pointerdown", stop);
  range.addEventListener("input", function () { stop(); show(Number(range.value)); });
  button.addEventListener("click", function () {
    if (timer !== null) { stop(); return; }
    if (Number(range.value) >= files.length) { show(1); }
    timer = setInterval(function () {
      show(Number(range.value) + 1);
      if (next.disabled) { stop(); }
    }, delay);
    updatePlayButton();
  });
});
</script>
"#;

/// Return the percent-encoded relative link of `file` in `folder` and its escaped display text.
fn relative_link(folder: &[String], file: &str) -> (String, String) {
    let components: Vec<&str> = folder.iter().map(String::as_str).chain([file]).collect();
    let link: Vec<String> = components.iter().map(|part| percent_encode(part)).collect();
    (link.join("/"), escape(&components.join("/")))
}

/// Return whether `name` has the extension `extension` in any letter case.
fn is_extension(name: &str, extension: &str) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|found| found.eq_ignore_ascii_case(extension))
}

/// Return the escaped heading of one index section: `This folder` or the relative subfolder path.
fn folder_label(section: &Section) -> String {
    if section.folder().is_empty() {
        "This folder".to_owned()
    } else {
        escape(&section.folder().join("/"))
    }
}

/// Add the figures of `directory` and of its subfolders to `sections`, depth first.
/// `relative` holds the components of `directory` below the indexed folder.
/// A folder with a frame-sequence manifest is one sequence section; its files and subfolders are
/// not searched. Folder entries that are links are not followed, so a link loop cannot repeat the
/// search.
fn collect_figures(
    directory: &Path,
    relative: &[String],
    sections: &mut Vec<Section>,
) -> Result<()> {
    let manifest = directory.join(crate::animation::FRAME_MANIFEST_FILE);
    if fs::symlink_metadata(&manifest).is_ok_and(|metadata| metadata.is_file()) {
        sections.push(Section::Sequence {
            folder: relative.to_vec(),
            manifest: crate::animation::read_manifest(&manifest)?,
        });
        return Ok(());
    }
    let mut files = Vec::new();
    let mut subfolders = Vec::new();
    let entries = fs::read_dir(directory).map_err(|error| io_error("read", directory, error))?;
    for entry in entries {
        let entry = entry.map_err(|error| io_error("read", directory, error))?;
        // `DirEntry::file_type` does not follow links: a link is neither a file nor a folder here.
        let kind = entry
            .file_type()
            .map_err(|error| io_error("inspect", &entry.path(), error))?;
        let name = entry.file_name();
        let figure = Path::new(&name).extension().is_some_and(|extension| {
            extension.eq_ignore_ascii_case("svg") || extension.eq_ignore_ascii_case("gif")
        });
        if kind.is_dir() {
            subfolders.push(unicode_name(&name, directory)?);
        } else if kind.is_file() && figure {
            files.push(unicode_name(&name, directory)?);
        }
    }
    files.sort();
    subfolders.sort();
    if !files.is_empty() {
        sections.push(Section::Files {
            folder: relative.to_vec(),
            files,
        });
    }
    for subfolder in subfolders {
        let path = directory.join(&subfolder);
        let mut components = relative.to_vec();
        components.push(subfolder);
        collect_figures(&path, &components, sections)?;
    }
    Ok(())
}

/// Return a file name as text, or an input error when it is not valid Unicode.
fn unicode_name(name: &OsStr, directory: &Path) -> Result<String> {
    name.to_str().map(str::to_owned).ok_or_else(|| {
        DesignOptError::InvalidInput(format!(
            "the name {name:?} in {} is not valid Unicode, so the figure index cannot link it",
            directory.display()
        ))
    })
}

/// Encode one path component for a relative URL.
/// Letters, digits, `-`, `.`, `_`, and `~` stay. Every other UTF-8 byte becomes `%XX`.
/// This is percent-encoding. It keeps spaces, `#`, `?`, and `%` in names from changing the link.
fn percent_encode(component: &str) -> String {
    let mut encoded = String::with_capacity(component.len());
    for byte in component.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            encoded.push(char::from(byte));
        } else {
            let _ = write!(encoded, "%{byte:02X}");
        }
    }
    encoded
}

/// Open a file or folder with the default program of the operating system, without waiting for it.
///
/// Input: `path` names an existing file or folder. A relative path starts at the current folder.
/// Output: `Ok(())` when the viewer process started. The function does not wait for the viewer,
/// so it does not block, and a viewer that starts and then fails is not detected.
///
/// The command is `explorer.exe` on Windows, `open` on macOS, and `xdg-open` on other Unix systems.
/// The viewer receives an absolute path in the ordinary form, not the extended Windows form
/// `\\?\C:\...`, which some viewers reject. The standard streams of the viewer are closed, so
/// its messages do not mix with the console.
///
/// # Errors
///
/// `Io` when the path does not exist, when no viewer command is known for the platform, or when the
/// viewer process cannot start. The function never panics.
pub fn open_in_default_viewer(path: impl AsRef<Path>) -> Result<()> {
    let path = std::path::absolute(path.as_ref())
        .map_err(|error| io_error("locate", path.as_ref(), error))?;
    if !path.exists() {
        return Err(DesignOptError::Io(format!(
            "cannot open {} in the default viewer: the path does not exist",
            path.display()
        )));
    }
    let mut command = viewer_command(&path)?;
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // The child is not awaited. On Unix, its exit status remains until this program ends.
    command
        .spawn()
        .map(drop)
        .map_err(|error| io_error("open in the default viewer", &path, error))
}

/// Return the Windows command that opens `path` with its default program.
#[cfg(windows)]
fn viewer_command(path: &Path) -> Result<Command> {
    use std::os::windows::process::CommandExt;
    let mut command = Command::new("explorer.exe");
    // Explorer reads commas as option separators. Quotes keep the whole path as one argument.
    // A Windows path cannot contain a quote character, so these quotes cannot be closed early.
    let mut quoted = std::ffi::OsString::from("\"");
    quoted.push(path.as_os_str());
    quoted.push("\"");
    command.raw_arg(quoted);
    Ok(command)
}

/// Return the macOS command that opens `path` with its default program.
#[cfg(target_os = "macos")]
fn viewer_command(path: &Path) -> Result<Command> {
    let mut command = Command::new("open");
    command.arg(path);
    Ok(command)
}

/// Return the freedesktop command that opens `path` with its default program on other Unix systems.
#[cfg(all(unix, not(target_os = "macos")))]
fn viewer_command(path: &Path) -> Result<Command> {
    let mut command = Command::new("xdg-open");
    command.arg(path);
    Ok(command)
}

/// Return an error on platforms without a known default-viewer command.
#[cfg(not(any(windows, unix)))]
fn viewer_command(path: &Path) -> Result<Command> {
    Err(DesignOptError::Io(format!(
        "cannot open {}: no default viewer command is known for this platform",
        path.display()
    )))
}

/// Return a typed I/O error that names the action and the path.
fn io_error(action: &str, path: &Path, error: io::Error) -> DesignOptError {
    DesignOptError::Io(format!("{action} {}: {error}", path.display()))
}
