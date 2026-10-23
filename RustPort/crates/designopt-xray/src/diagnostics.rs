//! Archive retained solution space optimization (SSO) arrays with their exact floating-point bit patterns.
//! Metadata preserves unavailable fields, producing inputs, counts, and history gaps.
//! These archives support numerical inspection. They contain no executable model and cannot resume model execution.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{Result, XRayError, XRayResourceLimits, XRaySession};
use designopt_core::DesignBox;
use designopt_io::archive::{
    ArchiveLimits, MetadataValue, Number, NumericArray, RunArchive, ZipLimits, encode_archive,
    read_archive,
};
use ndarray::{Array1, ArrayViewD};
use std::path::Path;

const DIAGNOSTIC_SCHEMA: &str = "designopt-xray-optimization-v1";

/// Convert X-Ray resource limits to bounded native diagnostic-archive limits.
/// Limit the manifest to 16 MiB and all expanded bytes to the configured output budget.
/// Item caps derive from that byte budget. No source inventory or manual array total is required.
pub fn diagnostic_archive_limits(limits: &XRayResourceLimits) -> Result<ArchiveLimits> {
    limits.validate()?;
    let bytes = limits.maximum_output_bytes.min(limits.maximum_memory_bytes);
    let result = ArchiveLimits {
        zip: ZipLimits {
            max_file_bytes: bytes,
            max_entry_bytes: bytes,
            max_total_bytes: bytes,
            max_entries: (bytes / 8).max(1),
        },
        max_manifest_bytes: bytes.min(16 * 1024 * 1024),
        max_arrays: (bytes / 16).max(1),
        max_metadata: (bytes / 8).max(1),
    };
    result.validate()?;
    Ok(result)
}

/// Read a bounded X-Ray diagnostic archive into typed metadata and exact numerical arrays.
/// Require the X-Ray diagnostic schema marker. Do not restore models, change a session, or claim exact continuation.
pub fn read_diagnostic_archive(
    path: impl AsRef<Path>,
    limits: &XRayResourceLimits,
) -> Result<RunArchive> {
    let run = read_archive(path, &diagnostic_archive_limits(limits)?)?;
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
    /// Copy actual retained native SSO diagnostics into a typed, row-major archive record.
    /// Preserve missing optional arrays as `MetadataValue::Missing`; empty retained arrays keep their explicit shapes.
    /// Historical evidence remains exportable and is marked historical. Producing and accepted configurations remain separate.
    /// Return an error when no live native diagnostics remain, including after portable-JSON-only restoration.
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
        let limits = &self.domain.config().limits;
        let mut archive = DiagnosticBuilder {
            run: RunArchive::default(),
            array_bytes: 0,
            maximum_array_bytes: limits.maximum_output_bytes.min(limits.maximum_memory_bytes),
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
        archive.text(
            "effective_options_json",
            &serde_json::to_string(&native.options).map_err(json_error)?,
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
        if let Some(work) = &native.model_work {
            archive.text(
                "model_work_json",
                &serde_json::to_string(work).map_err(json_error)?,
            );
        } else {
            archive.missing("model_work_json");
        }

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
            for (name, value) in [
                ("generate", record.timings.generate),
                ("evaluate", record.timings.evaluate),
                ("label", record.timings.label),
                ("trim", record.timings.trim),
                ("total", record.timings.total),
            ] {
                archive.number(&format!("{prefix}_{name}_seconds"), value);
            }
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

        archive.count(
            "partial_evaluation_records",
            native.partial_evaluation.len() as u64,
        );
        for (position, partial) in native.partial_evaluation.iter().enumerate() {
            let prefix = format!("partial_{position:06}");
            archive.text(&format!("{prefix}_adapter"), &partial.adapter);
            archive.text(
                &format!("{prefix}_sample_indices_json"),
                &serde_json::to_string(&partial.sample_indices).map_err(json_error)?,
            );
            archive.boolean_array(
                &format!("{prefix}_finalized"),
                partial.finalized.iter().copied(),
            )?;
            archive.array(
                &format!("{prefix}_performance_deficit"),
                partial.evaluation.performance_deficit().view().into_dyn(),
            )?;
            archive.array(
                &format!("{prefix}_physical_deficit"),
                partial
                    .evaluation
                    .physical_feasibility_deficit()
                    .view()
                    .into_dyn(),
            )?;
        }
        Ok(archive.run)
    }

    /// Encode retained native diagnostics as a bounded archive with bit-exact floating-point arrays.
    /// Preserve actual input provenance and unavailable fields. The result contains no executable model code.
    pub fn diagnostic_archive_bytes(&self) -> Result<Vec<u8>> {
        let archive = self.diagnostic_archive()?;
        Ok(encode_archive(
            &archive,
            &diagnostic_archive_limits(&self.domain.config().limits)?,
        )?)
    }

    /// Write a diagnostic archive exclusively to a new path. Refuse existing files and remove incomplete writes.
    /// This can export historical evidence, which remains explicitly marked and tied to its producing configuration.
    pub fn export_diagnostics(&self, path: impl AsRef<Path>) -> Result<()> {
        crate::export::write_new(path.as_ref(), &self.diagnostic_archive_bytes()?)
    }
}

/// Build explicit numerical evidence with a byte check before every array copy.
struct DiagnosticBuilder {
    run: RunArchive,
    array_bytes: usize,
    maximum_array_bytes: usize,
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
        if bytes > self.maximum_array_bytes {
            return Err(XRayError::InvalidInput(
                "retained diagnostic arrays exceed the configured expanded output/memory budget"
                    .into(),
            ));
        }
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
