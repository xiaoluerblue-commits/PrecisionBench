use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

use crate::{
    backend::{BackendDescriptor, GemmShape, QuantizationDescriptor, Validation},
    benchmark::statistics::Statistics,
    cli::{BackendKind, GemmPlotMetric},
    error::Result,
    hardware::{AccelerateExecutionContext, HardwareInfo, accelerate_execution_context},
};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct ReportMetadata {
    pub schema_version: u32,
    pub tool_version: &'static str,
    pub unix_timestamp_seconds: u64,
}

impl ReportMetadata {
    pub fn now() -> Self {
        Self {
            schema_version: 7,
            tool_version: env!("CARGO_PKG_VERSION"),
            unix_timestamp_seconds: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct BenchmarkReport {
    pub metadata: ReportMetadata,
    pub hardware: HardwareInfo,
    pub workload: WorkloadReport,
    pub backend: BackendReport,
    pub statistics: Statistics,
    pub device_statistics: Option<Statistics>,
    pub validation: Validation,
    pub samples_ms: Vec<f64>,
    /// Device/kernel samples correspond one-to-one with wall samples, or are empty when
    /// the API failed to supply a valid timestamp for any run.
    pub device_samples_ms: Vec<f64>,
}

#[derive(Debug, Serialize)]
pub struct WorkloadReport {
    pub kind: &'static str,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub warmup_runs: usize,
    pub requested_min_runs: usize,
    pub requested_min_duration_seconds: f64,
    pub requested_max_runs: usize,
    pub measured_runs: usize,
    pub measured_duration_seconds: f64,
    pub stop_reason: &'static str,
    pub seed: u64,
    pub algorithmic_operations: u128,
    /// Generic logical operation rate. Its interpretation is given by
    /// `algorithmic_operation_semantics`; it is not always floating-point work.
    pub median_giga_operations_per_second: f64,
    pub algorithmic_operation_semantics: &'static str,
    pub operation_rate_unit: &'static str,
}

#[derive(Debug, Serialize)]
pub struct BackendReport {
    pub requested: BackendKind,
    pub name: &'static str,
    pub device: &'static str,
    pub storage_datatype: &'static str,
    pub activation_datatype: &'static str,
    pub compute_datatype: &'static str,
    pub accumulator_datatype: &'static str,
    pub execution_mode: &'static str,
    pub timing_scope: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accelerate_execution_context: Option<AccelerateExecutionContext>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<QuantizationDescriptor>,
}

/// Exact semantic identity required before throughput values may be ranked.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, serde::Deserialize)]
pub struct ComparisonKey {
    pub workload: String,
    pub timing_scope: String,
    pub backend: String,
    pub storage_datatype: String,
    pub activation_datatype: String,
    pub compute_datatype: String,
    pub accumulator_datatype: String,
    pub algorithmic_operation_semantics: String,
    pub operation_rate_unit: String,
    pub quantization: Option<QuantizationComparisonKey>,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, serde::Deserialize)]
pub struct QuantizationComparisonKey {
    pub scheme: String,
    pub specification: Option<String>,
    pub element_encoding: Option<String>,
    pub weight_bits: u8,
    pub activation_bits: u8,
    pub group_axis: String,
    pub group_size: Option<usize>,
    pub scale_datatype: String,
    pub scale_layout: String,
    pub zero_point: i32,
    pub zero_point_policy: String,
}

impl From<&QuantizationDescriptor> for QuantizationComparisonKey {
    fn from(value: &QuantizationDescriptor) -> Self {
        Self {
            scheme: value.scheme.into(),
            specification: value.specification.map(str::to_owned),
            element_encoding: value.element_encoding.map(str::to_owned),
            weight_bits: value.weight_bits,
            activation_bits: value.activation_bits,
            group_axis: value.group_axis.into(),
            group_size: value.group_size,
            scale_datatype: value.scale_datatype.into(),
            scale_layout: value.scale_layout.into(),
            zero_point: value.zero_point,
            zero_point_policy: value.zero_point_policy.into(),
        }
    }
}

impl ComparisonKey {
    pub fn ensure_compatible(&self, other: &Self) -> Result<()> {
        if self == other {
            Ok(())
        } else {
            Err(crate::error::Error::InvalidConfiguration(
                "incompatible results cannot be ranked".to_owned(),
            ))
        }
    }
}

impl BenchmarkReport {
    pub fn comparison_key(&self) -> ComparisonKey {
        ComparisonKey {
            workload: self.workload.kind.to_owned(),
            timing_scope: self.backend.timing_scope.to_owned(),
            backend: self.backend.name.to_owned(),
            storage_datatype: self.backend.storage_datatype.to_owned(),
            activation_datatype: self.backend.activation_datatype.to_owned(),
            compute_datatype: self.backend.compute_datatype.to_owned(),
            accumulator_datatype: self.backend.accumulator_datatype.to_owned(),
            algorithmic_operation_semantics: self.workload.algorithmic_operation_semantics.into(),
            operation_rate_unit: self.workload.operation_rate_unit.into(),
            quantization: self.backend.quantization.as_ref().map(Into::into),
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        metadata: ReportMetadata,
        hardware: HardwareInfo,
        shape: GemmShape,
        warmup_runs: usize,
        requested_min_runs: usize,
        requested_min_duration_seconds: f64,
        requested_max_runs: usize,
        stop_reason: &'static str,
        seed: u64,
        requested_backend: BackendKind,
        backend: BackendDescriptor,
        quantization: Option<QuantizationDescriptor>,
        operations: u128,
        median_giga_operations_per_second: f64,
        samples_ms: Vec<f64>,
        device_samples_ms: Vec<f64>,
        statistics: Statistics,
        validation: Validation,
    ) -> Self {
        let measured_duration_seconds = samples_ms.iter().sum::<f64>() / 1_000.0;
        let device_statistics = Statistics::from_milliseconds(&device_samples_ms).ok();
        Self {
            metadata,
            hardware,
            workload: WorkloadReport {
                kind: backend.workload_kind.as_str(),
                m: shape.m,
                n: shape.n,
                k: shape.k,
                warmup_runs,
                requested_min_runs,
                requested_min_duration_seconds,
                requested_max_runs,
                measured_runs: samples_ms.len(),
                measured_duration_seconds,
                stop_reason,
                seed,
                algorithmic_operations: operations,
                median_giga_operations_per_second,
                algorithmic_operation_semantics: backend.algorithmic_operation_semantics,
                operation_rate_unit: backend.operation_rate_unit,
            },
            backend: BackendReport {
                requested: requested_backend,
                name: backend.name,
                device: backend.device,
                storage_datatype: backend.storage_datatype,
                activation_datatype: backend.activation_datatype,
                compute_datatype: backend.compute_datatype,
                accumulator_datatype: backend.accumulator_datatype,
                execution_mode: backend.execution_mode,
                timing_scope: backend.timing_scope,
                accelerate_execution_context: (backend.name == "accelerate-sgemm")
                    .then(accelerate_execution_context),
                quantization,
            },
            statistics,
            device_statistics,
            validation,
            samples_ms,
            device_samples_ms,
        }
    }

    pub fn print_terminal(&self) {
        println!("PrecisionBench v{}", self.metadata.tool_version);
        println!("{}", self.hardware);
        println!(
            "Workload: {} M={} N={} K={} | {:.3} Gop/run",
            self.workload.kind,
            self.workload.m,
            self.workload.n,
            self.workload.k,
            self.workload.algorithmic_operations as f64 / 1.0e9
        );
        println!(
            "Backend: {} | storage={} activation={} compute={} accumulator={} | mode={}",
            self.backend.name,
            self.backend.storage_datatype,
            self.backend.activation_datatype,
            self.backend.compute_datatype,
            self.backend.accumulator_datatype,
            self.backend.execution_mode
        );
        if let Some(context) = &self.backend.accelerate_execution_context {
            let qos = context
                .calling_thread_qos
                .value
                .as_deref()
                .unwrap_or("unknown");
            let threads = context
                .internal_thread_count
                .value
                .map_or_else(|| "unknown".to_owned(), |value| value.to_string());
            let control = context.thread_control.value.as_deref().unwrap_or("unknown");
            println!(
                "Accelerate context: calling-thread QoS={qos} | internal threads={threads} | thread control={control}"
            );
        }
        println!(
            "Samples: {} in {:.3} s | stop={}",
            self.workload.measured_runs,
            self.workload.measured_duration_seconds,
            self.workload.stop_reason
        );
        println!(
            "Median: {:.3} ms | P95: {:.3} ms | mean: {:.3} ms | stddev: {:.3} ms",
            self.statistics.median_ms,
            self.statistics.p95_ms,
            self.statistics.mean_ms,
            self.statistics.stddev_ms
        );
        println!(
            "Achieved: {:.3} {} (algorithmic; {})",
            self.workload.median_giga_operations_per_second,
            self.workload.operation_rate_unit,
            self.workload.algorithmic_operation_semantics
        );
        if let Some(quantization) = &self.backend.quantization {
            let group_size = quantization
                .group_size
                .map_or_else(|| "none".to_owned(), |value| value.to_string());
            println!(
                "Quantization: {} W{}A{} group-size={} scale={} zero-point={} ({})",
                quantization.scheme,
                quantization.weight_bits,
                quantization.activation_bits,
                group_size,
                quantization.scale_datatype,
                quantization.zero_point,
                quantization.zero_point_policy
            );
            if self.workload.kind == "decode-gemm" {
                println!(
                    "NOTE: decode-gemm throughput is equivalent algorithmic throughput, not native low-bit TOPS."
                );
            }
        }
        if let Some(device) = &self.device_statistics {
            println!(
                "Device/kernel median: {:.3} ms (not wall time)",
                device.median_ms
            );
        }
        println!(
            "Validation: passed ({} samples, max abs {:.3e}, max rel {:.3e}, RMSE {:.3e})",
            self.validation.checked_elements,
            self.validation.max_absolute_error,
            self.validation.max_relative_error,
            self.validation.rmse
        );
        if self.backend.name == "cpu-reference" {
            println!(
                "NOTE: cpu-reference is a correctness baseline, not optimized Apple hardware throughput."
            );
        }
    }

    pub fn write_json(&self, path: &Path) -> Result<()> {
        let mut writer = BufWriter::new(File::create(path)?);
        serde_json::to_writer_pretty(&mut writer, self)?;
        writer.write_all(b"\n")?;
        Ok(())
    }

    pub fn write_csv(&self, path: &Path) -> Result<()> {
        let mut writer = csv::Writer::from_path(path)?;
        writer.write_record([
            "run",
            "wall_latency_ms",
            "device_latency_ms",
            "backend",
            "timing_scope",
        ])?;
        for (index, sample) in self.samples_ms.iter().enumerate() {
            writer.write_record([
                (index + 1).to_string(),
                format!("{sample:.9}"),
                self.device_samples_ms
                    .get(index)
                    .map(|value| format!("{value:.9}"))
                    .unwrap_or_default(),
                self.backend.name.to_owned(),
                self.backend.timing_scope.to_owned(),
            ])?;
        }
        writer.flush()?;
        Ok(())
    }

    pub fn write_png(&self, path: &Path, metric: GemmPlotMetric) -> Result<()> {
        let (wall, device, unit, title) = match metric {
            GemmPlotMetric::Latency => (
                self.samples_ms.clone(),
                self.device_samples_ms.clone(),
                "ms",
                "GEMM latency by recorded run",
            ),
            GemmPlotMetric::OperationRate => {
                let rate = |milliseconds: &f64| {
                    self.workload.algorithmic_operations as f64 / (*milliseconds / 1_000.0) / 1.0e9
                };
                (
                    self.samples_ms.iter().map(rate).collect(),
                    self.device_samples_ms.iter().map(rate).collect(),
                    self.workload.operation_rate_unit,
                    "GEMM algorithmic operation rate by recorded run",
                )
            }
        };
        crate::report_plot::write_sample_plot(path, title, unit, &wall, &device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Validation;

    #[test]
    fn writes_raw_samples_to_csv() {
        let report = BenchmarkReport::new(
            ReportMetadata::now(),
            HardwareInfo::detect(),
            GemmShape { m: 1, n: 1, k: 1 },
            1,
            2,
            0.0,
            10,
            "minimum-runs-and-duration-satisfied",
            42,
            BackendKind::CpuReference,
            BackendDescriptor {
                workload_kind: crate::backend::WorkloadKind::DenseGemm,
                name: "test",
                device: "CPU",
                storage_datatype: "FP32",
                activation_datatype: "FP32",
                compute_datatype: "FP32",
                accumulator_datatype: "FP32",
                execution_mode: "reference",
                timing_scope: "wall",
                algorithmic_operation_semantics: crate::backend::FLOAT_GEMM_SEMANTICS,
                operation_rate_unit: "GFLOP/s",
            },
            None,
            2,
            0.002,
            vec![1.0, 2.0],
            Vec::new(),
            Statistics::from_milliseconds(&[1.0, 2.0]).unwrap(),
            Validation {
                checked_elements: 1,
                max_absolute_error: 0.0,
                max_relative_error: 0.0,
                rmse: 0.0,
            },
        );
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("samples.csv");
        report.write_csv(&path).unwrap();
        let csv = std::fs::read_to_string(path).unwrap();
        assert!(csv.contains("1,1.000000000,,test,wall"));
        assert!(csv.contains("2,2.000000000,,test,wall"));
    }

    #[test]
    fn accelerate_context_does_not_guess_internal_threads() {
        let report = BenchmarkReport::new(
            ReportMetadata::now(),
            HardwareInfo::detect(),
            GemmShape { m: 1, n: 1, k: 1 },
            0,
            1,
            0.0,
            1,
            "minimum-runs-and-duration-satisfied",
            1,
            BackendKind::Accelerate,
            BackendDescriptor {
                workload_kind: crate::backend::WorkloadKind::DenseGemm,
                name: "accelerate-sgemm",
                device: "CPU/system-library",
                storage_datatype: "FP32",
                activation_datatype: "FP32",
                compute_datatype: "FP32",
                accumulator_datatype: "FP32",
                execution_mode: "library",
                timing_scope: "synchronous wall",
                algorithmic_operation_semantics: crate::backend::FLOAT_GEMM_SEMANTICS,
                operation_rate_unit: "GFLOP/s",
            },
            None,
            2,
            0.002,
            vec![1.0],
            vec![],
            Statistics::from_milliseconds(&[1.0]).unwrap(),
            Validation {
                checked_elements: 1,
                max_absolute_error: 0.0,
                max_relative_error: 0.0,
                rmse: 0.0,
            },
        );
        let context = report.backend.accelerate_execution_context.unwrap();
        assert!(matches!(
            context.internal_thread_count.status,
            crate::hardware::EvidenceStatus::Unknown
        ));
        assert!(context.internal_thread_count.value.is_none());
        assert_eq!(
            context.thread_control.value.as_deref(),
            Some("uncontrolled")
        );
        assert!(context.calling_thread_qos.source.contains("pthread"));
    }
}
