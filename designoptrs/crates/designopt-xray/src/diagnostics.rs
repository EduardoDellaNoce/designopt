//! The diagnostic archive of a box solution space optimization (SSO) run.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{Result, XRayError, XRaySession};
use designopt_core::DesignBox;
use designopt_io::archive::{
    ArchiveCompression, ArchiveLimits, MetadataValue, Number, NumericArray, RunArchive, ZipLimits,
    encode_archive_with_compression, read_archive,
};
use ndarray::{Array1, ArrayViewD};
use std::path::Path;

const DIAGNOSTIC_SCHEMA: &str = "designopt-xray-optimization-v1";

/// Read an X-Ray diagnostic archive into typed metadata and bit-exact numerical arrays.
///
/// A diagnostic archive holds the retained arrays of one box solution space optimization (SSO) run: samples,
/// deficits, labels, and box snapshots, with the exact bit pattern of each float. The metadata keeps unavailable
/// fields as missing values, the producing inputs, the work counts, and the gaps of the history. The archive is for
/// numerical inspection: it holds no executable model, and it cannot restore a session or continue a run.
///
/// # Errors
///
/// The errors of the archive reader under `limits`, and `InvalidInput` for an archive without the X-Ray diagnostic
/// schema marker.
pub fn read_diagnostic_archive(
    path: impl AsRef<Path>,
    limits: &ArchiveLimits,
) -> Result<RunArchive> {
    let run = read_archive(path, limits)?;
    if run.metadata.get("xray_diagnostic_schema")
        != Some(&MetadataValue::Text(DIAGNOSTIC_SCHEMA.into()))
        || run.metadata.get("executable_model_included") != Some(&MetadataValue::Bool(false))
    {
        return Err(XRayError::InvalidInput(
            "archive is not a supported native X-Ray optimization diagnostic record".into(),
        ));
    }
    Ok(run)
}

impl XRaySession {
    /// Copy the retained diagnostics of the optimization into an archive record with row-major arrays.
    ///
    /// A missing optional array becomes `MetadataValue::Missing`; an empty retained array keeps its shape. Evidence
    /// that is not current is exported too, with `evidence_is_current` false. The producing and the accepted
    /// configurations stay separate entries.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when no optimization is retained, or when its detailed diagnostics are unavailable, for
    /// example after a read of a portable JSON session, which does not hold them.
    pub fn diagnostic_archive(&self) -> Result<RunArchive> {
        let result = self.optimization_result.as_ref().ok_or_else(|| {
            XRayError::InvalidInput("no optimization evidence is retained".into())
        })?;
        let native = result.diagnostics.as_ref().ok_or_else(|| {
            XRayError::InvalidInput(
                "detailed native optimization diagnostics are unavailable; portable JSON does not contain those arrays"
                    .into(),
            )
        })?;
        let mut archive = DiagnosticBuilder {
            run: RunArchive::default(),
            array_bytes: 0,
        };
        archive.text("xray_diagnostic_schema", DIAGNOSTIC_SCHEMA);
        archive.boolean("executable_model_included", false);
        archive.boolean("exact_continuation_supported", false);
        archive.boolean("evidence_is_current", self.optimization_current());
        archive.text("evaluator_id", &result.configuration.evaluator_id);
        archive.text("evaluator_version", &result.configuration.evaluator_version);
        archive.text(
            "producing_input_stamp_json",
            &serde_json::to_string(&result.producing_configuration).map_err(json_error)?,
        );
        archive.text(
            "producing_configuration_json",
            &result.producing_configuration.configuration,
        );
        archive.text(
            "current_configuration_json",
            &serde_json::to_string(self.domain.config()).map_err(json_error)?,
        );
        archive.count(
            "producing_domain_identity",
            result.producing_configuration.domain_identity,
        );
        archive.count(
            "producing_domain_revision",
            result.producing_configuration.domain_revision,
        );
        if let Some(stamp) = &self.optimization_configuration {
            archive.text(
                "accepted_input_stamp_json",
                &serde_json::to_string(stamp).map_err(json_error)?,
            );
            archive.text("accepted_configuration_json", &stamp.configuration);
            archive.count("accepted_domain_revision", stamp.domain_revision);
        } else {
            archive.missing("accepted_input_stamp_json");
            archive.missing("accepted_configuration_json");
            archive.missing("accepted_domain_revision");
        }
        // The executed options: allocated phase limits, executed schedules, and the clipped initial growth rate.
        archive.text(
            "effective_options_json",
            &serde_json::to_string(&native.effective_options).map_err(json_error)?,
        );
        archive.text(
            "termination_reason",
            &format!("{:?}", native.termination_reason),
        );
        archive.count("completed_iterations", native.n_iterations as u64);
        archive.count("evaluated_rows", native.evaluated_rows as u64);
        archive.count("evaluation_batches", native.evaluation_batches as u64);
        archive.number("elapsed_seconds", native.elapsed_seconds);
        archive.number("final_measure", native.final_measure);
        archive.count("seed", result.seed);
        archive.text("random_algorithm", &result.random_algorithm);
        if let Some(provenance) = &native.random_provenance {
            archive.text(
                "native_random_provenance_json",
                &serde_json::to_string(provenance).map_err(json_error)?,
            );
        } else {
            archive.missing("native_random_provenance_json");
        }
        archive.boolean("history_retention_requested", native.options.retain_history);
        archive.count("retained_history_records", native.iterations.len() as u64);
        archive.text(
            "boolean_array_encoding",
            "0=false; 1=true; missing arrays have explicit Missing metadata",
        );
        archive.text(
            "retention_contract",
            "Only requested and actually retained arrays are present. History record positions are chronological; phase_iteration is one-based within its phase.",
        );
        archive.bounds("initial_box", &native.initial_design)?;
        archive.bounds("design_space", &native.design_space)?;
        archive.bounds("candidate_box", &native.candidate_box)?;

        for (position, record) in native.iterations.iter().enumerate() {
            let prefix = format!("iteration_{position:06}");
            archive.text(&format!("{prefix}_phase"), &format!("{:?}", record.phase));
            archive.count(
                &format!("{prefix}_phase_iteration"),
                record.iteration as u64,
            );
            archive.count(
                &format!("{prefix}_sample_count"),
                record.number_samples as u64,
            );
            archive.count(
                &format!("{prefix}_acceptable_count"),
                record.number_acceptable as u64,
            );
            archive.count(
                &format!("{prefix}_useful_count"),
                record.number_useful as u64,
            );
            archive.count(&format!("{prefix}_joint_count"), record.number_joint as u64);
            archive.number(&format!("{prefix}_purity"), record.purity);
            archive.boolean(&format!("{prefix}_rolled_back"), record.rolled_back);
            archive.number(&format!("{prefix}_measure_before"), record.measure_before);
            archive.number(&format!("{prefix}_measure_after"), record.measure_after);
            if let Some(rate) = record.growth_rate {
                archive.number(&format!("{prefix}_growth_rate"), rate);
            } else {
                archive.missing(&format!("{prefix}_growth_rate"));
            }
            // A stage that did not run in this iteration has no time, so its value is missing, not zero.
            for (name, value) in [
                ("generate", record.timings.generate),
                ("evaluate", record.timings.evaluate),
                ("label", record.timings.label),
                ("trim", record.timings.trim),
            ] {
                let key = format!("{prefix}_{name}_seconds");
                match value {
                    Some(seconds) => archive.number(&key, seconds),
                    None => archive.missing(&key),
                }
            }
            archive.number(&format!("{prefix}_total_seconds"), record.timings.total);
            archive.optional_bounds(
                &format!("{prefix}_box_before"),
                record.candidate_box_before_trim.as_ref(),
            )?;
            archive.optional_bounds(
                &format!("{prefix}_box_after"),
                record.candidate_box_after_trim.as_ref(),
            )?;
            let sample_name = format!("{prefix}_samples");
            if let Some(samples) = &record.samples {
                archive.array(&sample_name, samples.view().into_dyn())?;
            } else {
                archive.missing(&sample_name);
            }
            let evaluation_name = format!("{prefix}_evaluation");
            if let Some(evaluation) = &record.evaluation {
                archive.text(&evaluation_name, "available");
                archive.array(
                    &format!("{prefix}_performance_deficit"),
                    evaluation.performance_deficit().view().into_dyn(),
                )?;
                archive.array(
                    &format!("{prefix}_physical_deficit"),
                    evaluation.physical_feasibility_deficit().view().into_dyn(),
                )?;
            } else {
                archive.missing(&evaluation_name);
            }
            let labels_name = format!("{prefix}_labels");
            if let Some(labels) = &record.labels {
                archive.text(&labels_name, "available");
                archive.array(&format!("{prefix}_score"), labels.score.view().into_dyn())?;
                for (name, values) in [
                    ("good_performance", &labels.is_good_performance),
                    ("physically_feasible", &labels.is_physically_feasible),
                    ("acceptable", &labels.is_acceptable),
                    ("useful", &labels.is_useful),
                ] {
                    archive.boolean_array(&format!("{prefix}_{name}"), values.iter().copied())?;
                }
            } else {
                archive.missing(&labels_name);
            }
            let trimming_name = format!("{prefix}_trimming");
            if let Some(trim) = &record.trimming {
                archive.text(&trimming_name, "available");
                archive.bounds(&format!("{prefix}_trimmed_box"), &trim.candidate_box)?;
                archive.number(&format!("{prefix}_trimming_measure"), trim.measure);
                archive.count(
                    &format!("{prefix}_trimming_passes"),
                    trim.passes_completed as u64,
                );
                archive.boolean(&format!("{prefix}_trimming_complete"), trim.search_complete);
                archive.count(
                    &format!("{prefix}_residual_exclusions"),
                    trim.residual_exclusions as u64,
                );
            } else {
                archive.missing(&trimming_name);
            }
        }

        Ok(archive.run)
    }

    /// Encode [`diagnostic_archive`](Self::diagnostic_archive) as ZIP bytes with deflated entries.
    ///
    /// # Errors
    ///
    /// The errors of [`diagnostic_archive`](Self::diagnostic_archive) and of the encoder.
    pub fn diagnostic_archive_bytes(&self) -> Result<Vec<u8>> {
        self.diagnostic_archive_bytes_with_compression(ArchiveCompression::Deflated)
    }

    /// Encode [`diagnostic_archive`](Self::diagnostic_archive) as ZIP bytes with the selected compression for
    /// every entry.
    ///
    /// `Deflated` gives the smallest file. `Stored` writes the array bytes
    /// without compression, which is faster and gives a larger file; uniformly sampled coordinates
    /// compress little, while labels and infinite deficits compress well. The decoded arrays and
    /// metadata are bit-identical for both methods. A reader with a `max_file_bytes` limit can
    /// reject a stored archive whose deflated form fits that limit.
    ///
    /// # Errors
    ///
    /// The errors of [`diagnostic_archive`](Self::diagnostic_archive) and of the encoder.
    pub fn diagnostic_archive_bytes_with_compression(
        &self,
        compression: ArchiveCompression,
    ) -> Result<Vec<u8>> {
        let archive = self.diagnostic_archive()?;
        Ok(encode_archive_with_compression(
            &archive,
            &output_archive_limits(),
            compression,
        )?)
    }

    /// Write [`diagnostic_archive_bytes`](Self::diagnostic_archive_bytes) to a new file.
    ///
    /// The write never replaces an existing file, and an incomplete write is removed.
    ///
    /// # Errors
    ///
    /// The errors of the encoding, and `Io` for an existing path or a failed write.
    pub fn export_diagnostics(&self, path: impl AsRef<Path>) -> Result<()> {
        self.export_diagnostics_with_compression(path, ArchiveCompression::Deflated)
    }

    /// Write a diagnostic archive as [`export_diagnostics`](Self::export_diagnostics) does, with the compression
    /// of [`diagnostic_archive_bytes_with_compression`](Self::diagnostic_archive_bytes_with_compression).
    ///
    /// # Errors
    ///
    /// As [`export_diagnostics`](Self::export_diagnostics).
    pub fn export_diagnostics_with_compression(
        &self,
        path: impl AsRef<Path>,
        compression: ArchiveCompression,
    ) -> Result<()> {
        crate::export::write_new(
            path.as_ref(),
            &self.diagnostic_archive_bytes_with_compression(compression)?,
        )
    }
}

/// Build explicit numerical evidence with checked byte accounting before every array copy.
struct DiagnosticBuilder {
    run: RunArchive,
    array_bytes: usize,
}

impl DiagnosticBuilder {
    /// Store literal text metadata. Empty text remains available text, distinct from Missing.
    fn text(&mut self, name: &str, value: &str) {
        self.run
            .metadata
            .insert(name.into(), MetadataValue::Text(value.into()));
    }
    /// Store an actual unsigned count without floating-point conversion.
    fn count(&mut self, name: &str, value: u64) {
        self.run
            .metadata
            .insert(name.into(), MetadataValue::Unsigned(value));
    }
    /// Store a scalar with explicit finite, infinite, or NaN tagging.
    fn number(&mut self, name: &str, value: f64) {
        self.run
            .metadata
            .insert(name.into(), MetadataValue::Number(Number::from_f64(value)));
    }
    /// Store an actual Boolean value independently of numerical-array availability.
    fn boolean(&mut self, name: &str, value: bool) {
        self.run
            .metadata
            .insert(name.into(), MetadataValue::Bool(value));
    }
    /// Mark a field unavailable. This never creates a zero-filled numerical array.
    fn missing(&mut self, name: &str) {
        self.run
            .metadata
            .insert(name.into(), MetadataValue::Missing);
    }
    /// Check numerical bytes before copying one arbitrary-rank array, retaining exact element bit patterns.
    fn array(&mut self, name: &str, values: ArrayViewD<'_, f64>) -> Result<()> {
        let bytes = values
            .len()
            .checked_mul(8)
            .and_then(|n| self.array_bytes.checked_add(n))
            .ok_or_else(|| {
                XRayError::InvalidInput("diagnostic array byte count overflows".into())
            })?;
        if self.run.arrays.contains_key(name) {
            return Err(XRayError::InvalidInput(
                "duplicate diagnostic array name".into(),
            ));
        }
        self.run
            .arrays
            .insert(name.into(), NumericArray::from_ndarray(values));
        self.array_bytes = bytes;
        Ok(())
    }
    /// Encode one Boolean vector as explicit 0/1 floating-point values and record the encoding contract in metadata.
    fn boolean_array(&mut self, name: &str, values: impl Iterator<Item = bool>) -> Result<()> {
        let values = Array1::from_iter(values.map(|value| if value { 1.0 } else { 0.0 }));
        self.array(name, values.view().into_dyn())
    }
    /// Store both finite coordinate vectors of one available design box.
    fn bounds(&mut self, prefix: &str, bounds: &DesignBox) -> Result<()> {
        self.array(&format!("{prefix}_lower"), bounds.lower().view().into_dyn())?;
        self.array(&format!("{prefix}_upper"), bounds.upper().view().into_dyn())
    }
    /// Store available box vectors or an explicit Missing marker without inventing geometry.
    fn optional_bounds(&mut self, prefix: &str, bounds: Option<&DesignBox>) -> Result<()> {
        if let Some(bounds) = bounds {
            self.text(prefix, "available");
            self.bounds(prefix, bounds)
        } else {
            self.missing(prefix);
            Ok(())
        }
    }
}

/// Preserve a serialization failure as a typed X-Ray configuration failure.
fn json_error(error: serde_json::Error) -> XRayError {
    XRayError::InvalidInput(error.to_string())
}

/// Admit representable output to the generic archive encoder. Security policies belong to archive readers.
/// The sentinel-aware byte bound is the largest representable encoder value, not a study resource policy.
fn output_archive_limits() -> ArchiveLimits {
    ArchiveLimits {
        zip: ZipLimits {
            max_file_bytes: usize::MAX - 1,
            max_entry_bytes: usize::MAX - 1,
            max_total_bytes: usize::MAX - 1,
            max_entries: usize::MAX,
        },
        max_manifest_bytes: usize::MAX - 1,
        max_arrays: usize::MAX,
        max_metadata: usize::MAX,
    }
}
