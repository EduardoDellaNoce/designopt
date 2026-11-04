//! Print registry metadata as JSON. This program never runs an operation.
use std::io::{self, Write};
use std::process::ExitCode;

/// Write one JSON metadata document to standard output, or fail without partial JSON.
fn main() -> ExitCode {
    match designopt_c::ffi::metadata_json() {
        Ok(json) => {
            let mut stdout = io::stdout().lock();
            if writeln!(stdout, "{json}").is_ok() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(message) => {
            let _ = writeln!(io::stderr().lock(), "designopt-describe: {message}");
            ExitCode::FAILURE
        }
    }
}
