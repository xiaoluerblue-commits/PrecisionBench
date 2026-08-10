use std::{
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    benchmark::statistics::Statistics,
    cli::CompareArgs,
    error::{Error, Result},
    report::{ComparisonKey, QuantizationComparisonKey},
};

const SUPPORTED_SCHEMA_VERSION: u32 = 8;

#[derive(Debug, Deserialize)]
struct GemmReportInput {
    metadata: MetadataInput,
    workload: WorkloadInput,
    backend: BackendInput,
    validation: ValidationInput,
    samples_ms: Vec<f64>,
    device_samples_ms: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct MetadataInput {
    schema_version: u32,
}

#[derive(Debug, Deserialize)]
struct WorkloadInput {
    kind: String,
    algorithmic_operations: u128,
    algorithmic_operation_semantics: String,
    operation_rate_unit: String,
}

#[derive(Debug, Deserialize)]
struct BackendInput {
    name: String,
    storage_datatype: String,
    activation_datatype: String,
    compute_datatype: String,
    accumulator_datatype: String,
    timing_scope: String,
    #[serde(default)]
    quantization: Option<QuantizationComparisonKey>,
}

#[derive(Debug, Deserialize)]
struct ValidationInput {
    checked_elements: usize,
    max_absolute_error: f64,
    max_relative_error: f64,
    rmse: f64,
}

#[derive(Debug, Serialize)]
pub(crate) struct ComparisonReport {
    schema_version: u32,
    comparison_key: ComparisonKey,
    baseline: SourceSummary,
    candidate: SourceSummary,
    wall: MetricDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    device: Option<MetricDelta>,
}

#[derive(Debug, Serialize)]
struct SourceSummary {
    path: PathBuf,
    samples: usize,
    algorithmic_operations_per_run: u128,
}

#[derive(Debug, Serialize)]
struct MetricDelta {
    baseline_median_latency_ms: f64,
    candidate_median_latency_ms: f64,
    latency_delta_ms: f64,
    latency_delta_percent: f64,
    baseline_median_giga_operations_per_second: f64,
    candidate_median_giga_operations_per_second: f64,
    operation_rate_delta_giga_operations_per_second: f64,
    operation_rate_delta_percent: f64,
    operation_rate_unit: String,
}

pub(crate) fn run(mut args: CompareArgs) -> Result<()> {
    if args.list_published || !args.published.is_empty() {
        let catalog = crate::published::read_catalog(&args.catalog_url)
            .map_err(|error| invalid(error.to_string()))?;
        if args.list_published {
            println!("ASSESSMENT ID\tDEVICE\tVERSION\tPROFILE\tGENERATED");
            for entry in catalog.entries() {
                println!(
                    "{}\t{}\t{}\t{}\t{}",
                    entry.assessment_id,
                    entry.device_label,
                    entry.tool_version,
                    entry.profile,
                    entry.generated_unix_seconds
                );
            }
            return Ok(());
        }
        if args.inputs.len() != 1 || !args.inputs[0].is_dir() {
            return Err(invalid(
                "published comparison requires exactly one local assessment directory",
            ));
        }
        let (profile, assessment_schema) = local_assessment_contract(&args.inputs[0])?;
        let cache = args
            .cache_dir
            .clone()
            .unwrap_or_else(default_published_cache);
        for selector in &args.published {
            let entry = catalog
                .select_compatible(selector, &profile, assessment_schema)
                .map_err(|error| invalid(error.to_string()))?;
            let directory = crate::published::download_assessment(&args.catalog_url, entry, &cache)
                .map_err(|error| invalid(error.to_string()))?;
            args.inputs.push(directory);
        }
    }
    if args.inputs.len() < 2 {
        return Err(invalid(
            "compare requires two inputs, or one local assessment with --published",
        ));
    }
    let directory_count = args.inputs.iter().filter(|path| path.is_dir()).count();
    if directory_count == args.inputs.len() {
        return crate::compare_results::run(args);
    }
    if directory_count != 0 {
        return Err(invalid(
            "compare inputs must be either all raw JSON files or all assessment directories",
        ));
    }
    if args.inputs.len() != 2 {
        return Err(invalid(format!(
            "raw report comparison requires exactly 2 JSON files; received {}",
            args.inputs.len()
        )));
    }
    let baseline_path = &args.inputs[0];
    let candidate_path = &args.inputs[1];
    let baseline = read_gemm(baseline_path)?;
    let candidate = read_gemm(candidate_path)?;
    let report = compare(baseline_path, baseline, candidate_path, candidate)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        report.print_terminal();
    }
    if let Some(path) = args.export_json {
        let mut writer = BufWriter::new(File::create(&path)?);
        serde_json::to_writer_pretty(&mut writer, &report)?;
        writer.write_all(b"\n")?;
        if !args.json {
            println!("JSON comparison: {}", path.display());
        }
    }
    Ok(())
}

fn default_published_cache() -> PathBuf {
    if let Some(path) = std::env::var_os("PRECISIONBENCH_CACHE_DIR") {
        return PathBuf::from(path).join("published");
    }
    if cfg!(target_os = "macos")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join("Library/Caches/PrecisionBench/published");
    }
    if let Some(cache) = std::env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(cache).join("precision-bench/published");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".cache/precision-bench/published");
    }
    std::env::temp_dir().join("precisionbench-published-cache")
}

fn local_assessment_contract(path: &Path) -> Result<(String, u32)> {
    let report = if path.join("report.json").is_file() {
        path.join("report.json")
    } else {
        let mut candidates = std::fs::read_dir(path)?
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.path().join("report.json"))
            .filter(|candidate| candidate.is_file())
            .collect::<Vec<_>>();
        candidates.sort();
        match candidates.as_slice() {
            [only] => only.clone(),
            _ => {
                return Err(invalid(
                    "local assessment must contain report.json directly or in one profile directory",
                ));
            }
        }
    };
    let value: serde_json::Value = serde_json::from_reader(File::open(report)?)?;
    let profile = value
        .get("profile")
        .and_then(serde_json::Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| invalid("local assessment report has no profile"))?;
    let schema = value
        .get("schema_version")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| invalid("local assessment report has no valid schema_version"))?;
    Ok((profile.to_owned(), schema))
}

fn read_gemm(path: &Path) -> Result<GemmReportInput> {
    let report: GemmReportInput = serde_json::from_reader(File::open(path)?)?;
    if report.metadata.schema_version != SUPPORTED_SCHEMA_VERSION {
        return Err(invalid(format!(
            "{} uses unsupported report schema {}; expected {}",
            path.display(),
            report.metadata.schema_version,
            SUPPORTED_SCHEMA_VERSION
        )));
    }
    if !matches!(report.workload.kind.as_str(), "dense-gemm" | "decode-gemm") {
        return Err(invalid(format!(
            "{} is workload {:?}; compare accepts only dense-gemm or decode-gemm reports",
            path.display(),
            report.workload.kind
        )));
    }
    validate_input(path, &report)?;
    Ok(report)
}

fn validate_input(path: &Path, report: &GemmReportInput) -> Result<()> {
    let errors = [
        report.validation.max_absolute_error,
        report.validation.max_relative_error,
        report.validation.rmse,
    ];
    if report.validation.checked_elements == 0 || errors.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(invalid(format!(
            "{} does not contain a valid passed validation result",
            path.display()
        )));
    }
    if report.workload.algorithmic_operations == 0
        || report.workload.algorithmic_operation_semantics.is_empty()
        || report.workload.operation_rate_unit.is_empty()
        || report.backend.activation_datatype.is_empty()
        || report.samples_ms.is_empty()
        || report
            .samples_ms
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(invalid(format!(
            "{} has invalid GEMM operations or raw wall samples",
            path.display()
        )));
    }
    if !report.device_samples_ms.is_empty()
        && (report.device_samples_ms.len() != report.samples_ms.len()
            || report
                .device_samples_ms
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0))
    {
        return Err(invalid(format!(
            "{} has incomplete or invalid device samples",
            path.display()
        )));
    }
    Ok(())
}

fn compare(
    baseline_path: &Path,
    baseline: GemmReportInput,
    candidate_path: &Path,
    candidate: GemmReportInput,
) -> Result<ComparisonReport> {
    let baseline_key = key(&baseline);
    let candidate_key = key(&candidate);
    baseline_key.ensure_compatible(&candidate_key)?;
    if baseline.workload.algorithmic_operation_semantics
        != candidate.workload.algorithmic_operation_semantics
    {
        return Err(invalid(
            "compatible keys have different operation semantics",
        ));
    }
    let unit = baseline.workload.operation_rate_unit.clone();
    let wall = metric_delta(
        &baseline.samples_ms,
        baseline.workload.algorithmic_operations,
        &candidate.samples_ms,
        candidate.workload.algorithmic_operations,
        &unit,
    )?;
    let device = if baseline.device_samples_ms.is_empty() && candidate.device_samples_ms.is_empty()
    {
        None
    } else if baseline.device_samples_ms.is_empty() || candidate.device_samples_ms.is_empty() {
        return Err(invalid("device timing is present in only one report"));
    } else {
        Some(metric_delta(
            &baseline.device_samples_ms,
            baseline.workload.algorithmic_operations,
            &candidate.device_samples_ms,
            candidate.workload.algorithmic_operations,
            &unit,
        )?)
    };
    Ok(ComparisonReport {
        schema_version: 1,
        comparison_key: baseline_key,
        baseline: SourceSummary {
            path: baseline_path.to_owned(),
            samples: baseline.samples_ms.len(),
            algorithmic_operations_per_run: baseline.workload.algorithmic_operations,
        },
        candidate: SourceSummary {
            path: candidate_path.to_owned(),
            samples: candidate.samples_ms.len(),
            algorithmic_operations_per_run: candidate.workload.algorithmic_operations,
        },
        wall,
        device,
    })
}

fn key(report: &GemmReportInput) -> ComparisonKey {
    ComparisonKey {
        workload: report.workload.kind.clone(),
        timing_scope: report.backend.timing_scope.clone(),
        backend: report.backend.name.clone(),
        storage_datatype: report.backend.storage_datatype.clone(),
        activation_datatype: report.backend.activation_datatype.clone(),
        compute_datatype: report.backend.compute_datatype.clone(),
        accumulator_datatype: report.backend.accumulator_datatype.clone(),
        algorithmic_operation_semantics: report.workload.algorithmic_operation_semantics.clone(),
        operation_rate_unit: report.workload.operation_rate_unit.clone(),
        quantization: report.backend.quantization.clone(),
    }
}

fn metric_delta(
    baseline: &[f64],
    baseline_ops: u128,
    candidate: &[f64],
    candidate_ops: u128,
    unit: &str,
) -> Result<MetricDelta> {
    let baseline_ms = Statistics::from_milliseconds(baseline)?.median_ms;
    let candidate_ms = Statistics::from_milliseconds(candidate)?.median_ms;
    let baseline_rate = baseline_ops as f64 / (baseline_ms / 1_000.0) / 1.0e9;
    let candidate_rate = candidate_ops as f64 / (candidate_ms / 1_000.0) / 1.0e9;
    Ok(MetricDelta {
        baseline_median_latency_ms: baseline_ms,
        candidate_median_latency_ms: candidate_ms,
        latency_delta_ms: candidate_ms - baseline_ms,
        latency_delta_percent: (candidate_ms / baseline_ms - 1.0) * 100.0,
        baseline_median_giga_operations_per_second: baseline_rate,
        candidate_median_giga_operations_per_second: candidate_rate,
        operation_rate_delta_giga_operations_per_second: candidate_rate - baseline_rate,
        operation_rate_delta_percent: (candidate_rate / baseline_rate - 1.0) * 100.0,
        operation_rate_unit: unit.to_owned(),
    })
}

impl ComparisonReport {
    fn print_terminal(&self) {
        println!(
            "Compatible GEMM comparison: {} / {} / {}",
            self.comparison_key.backend,
            self.comparison_key.compute_datatype,
            self.comparison_key.accumulator_datatype
        );
        println!(
            "Wall median latency: {:.6} -> {:.6} ms ({:+.3}%)",
            self.wall.baseline_median_latency_ms,
            self.wall.candidate_median_latency_ms,
            self.wall.latency_delta_percent
        );
        println!(
            "Wall operation rate: {:.3} -> {:.3} {} ({:+.3}%)",
            self.wall.baseline_median_giga_operations_per_second,
            self.wall.candidate_median_giga_operations_per_second,
            self.wall.operation_rate_unit,
            self.wall.operation_rate_delta_percent
        );
        if let Some(device) = &self.device {
            println!(
                "Device median latency: {:.6} -> {:.6} ms ({:+.3}%)",
                device.baseline_median_latency_ms,
                device.candidate_median_latency_ms,
                device.latency_delta_percent
            );
        }
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidConfiguration(message.into())
}
