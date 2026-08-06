use std::{
    fs::File,
    hint::black_box,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

use serde::Serialize;

use crate::{
    backend::{GemmShape, Validation, data::GemmData},
    benchmark::statistics::Statistics,
    cli::{EndToEndArgs, EndToEndBackendKind},
    error::{Error, Result},
    hardware::HardwareInfo,
    report::{ComparisonKey, ReportMetadata},
};

const WORKLOAD_KIND: &str = "end-to-end-cpu-gemm";
const TIMING_SCOPE: &str = "synchronous wall: allocate A/B/C + deterministic FP32 input generation + CPU reference GEMM + output consumption; excludes deallocation and validation";

#[derive(Debug, Serialize)]
struct EndToEndReport {
    metadata: ReportMetadata,
    hardware: HardwareInfo,
    workload: EndToEndWorkload,
    backend: EndToEndBackend,
    comparison_key: ComparisonKey,
    timing_components: TimingComponents,
    statistics: Statistics,
    validation: Validation,
    samples_ms: Vec<f64>,
    /// CPU reference exposes no separate device clock.
    device_samples_ms: Vec<f64>,
}

#[derive(Debug, Serialize)]
struct EndToEndWorkload {
    kind: &'static str,
    m: usize,
    n: usize,
    k: usize,
    warmup_runs: usize,
    requested_min_runs: usize,
    requested_min_duration_seconds: f64,
    requested_max_runs: usize,
    measured_runs: usize,
    measured_duration_seconds: f64,
    stop_reason: &'static str,
    seed: u64,
    algorithmic_operations: u128,
    median_effective_giga_operations_per_second: f64,
    algorithmic_operation_semantics: &'static str,
    operation_rate_unit: &'static str,
    allocated_input_bytes_per_run: u128,
    allocated_output_bytes_per_run: u128,
    byte_semantics: &'static str,
}

#[derive(Debug, Serialize)]
struct EndToEndBackend {
    requested: EndToEndBackendKind,
    name: &'static str,
    device: &'static str,
    storage_datatype: &'static str,
    activation_datatype: &'static str,
    compute_datatype: &'static str,
    accumulator_datatype: &'static str,
    execution_mode: &'static str,
    timing_scope: &'static str,
}

#[derive(Debug, Serialize)]
struct TimingComponents {
    allocation: ComponentScope,
    input_preparation: ComponentScope,
    host_to_device_transfer: ComponentScope,
    execution: ComponentScope,
    synchronization: ComponentScope,
    output_consumption: ComponentScope,
    deallocation: ComponentScope,
    validation: ComponentScope,
}

#[derive(Debug, Serialize)]
struct ComponentScope {
    included: bool,
    detail: &'static str,
}

pub(crate) fn run(args: EndToEndArgs) -> Result<()> {
    let json = args.export_json.clone();
    let csv = args.export_csv.clone();
    let report = measure(args)?;
    report.print_terminal();
    if let Some(path) = json {
        report.write_json(&path)?;
        println!("JSON report: {}", path.display());
    }
    if let Some(path) = csv {
        report.write_csv(&path)?;
        println!("CSV samples: {}", path.display());
    }
    Ok(())
}

fn measure(args: EndToEndArgs) -> Result<EndToEndReport> {
    if args.max_runs < args.min_runs {
        return Err(Error::InvalidConfiguration(format!(
            "max-runs ({}) must be greater than or equal to min-runs ({})",
            args.max_runs, args.min_runs
        )));
    }
    let shape = GemmShape {
        m: args.m,
        n: args.n,
        k: args.k,
    };
    let operations = operations(shape)?;
    let input_bytes = matrix_bytes(shape.m, shape.k)?
        .checked_add(matrix_bytes(shape.k, shape.n)?)
        .ok_or(Error::DimensionOverflow)?;
    let output_bytes = matrix_bytes(shape.m, shape.n)?;

    for _ in 0..args.warmup {
        let _ = execute_once(shape, args.seed)?;
    }
    let mut samples_ms = Vec::with_capacity(args.min_runs.min(args.max_runs));
    let mut duration = 0.0;
    let mut latest = None;
    while samples_ms.len() < args.min_runs || duration < args.min_duration {
        if samples_ms.len() == args.max_runs {
            break;
        }
        let started = Instant::now();
        let data = execute_once(shape, args.seed)?;
        let seconds = started.elapsed().as_secs_f64();
        samples_ms.push(seconds * 1_000.0);
        duration += seconds;
        latest = Some(data);
    }
    let validation = latest.ok_or(Error::EmptySamples)?.validate()?;
    let statistics = Statistics::from_milliseconds(&samples_ms)?;
    let stop_reason = if duration >= args.min_duration {
        "minimum-runs-and-duration-satisfied"
    } else {
        "maximum-runs-reached-before-duration"
    };
    let backend = EndToEndBackend {
        requested: args.backend,
        name: "cpu-reference-end-to-end",
        device: "CPU/host-memory",
        storage_datatype: "FP32",
        activation_datatype: "FP32",
        compute_datatype: "FP32",
        accumulator_datatype: "FP32",
        execution_mode: "allocate-generate-synchronous-reference-gemm-consume",
        timing_scope: TIMING_SCOPE,
    };
    let comparison_key = ComparisonKey {
        workload: WORKLOAD_KIND.into(),
        timing_scope: TIMING_SCOPE.into(),
        backend: backend.name.into(),
        storage_datatype: backend.storage_datatype.into(),
        activation_datatype: backend.activation_datatype.into(),
        compute_datatype: backend.compute_datatype.into(),
        accumulator_datatype: backend.accumulator_datatype.into(),
        algorithmic_operation_semantics: "2*M*N*K divided by full scoped wall time; an end-to-end effective rate, not kernel-only throughput".into(),
        operation_rate_unit: "effective GFLOP/s".into(),
        quantization: None,
    };
    Ok(EndToEndReport {
        metadata: ReportMetadata::now(),
        hardware: HardwareInfo::detect(),
        comparison_key,
        workload: EndToEndWorkload {
            kind: WORKLOAD_KIND,
            m: shape.m,
            n: shape.n,
            k: shape.k,
            warmup_runs: args.warmup,
            requested_min_runs: args.min_runs,
            requested_min_duration_seconds: args.min_duration,
            requested_max_runs: args.max_runs,
            measured_runs: samples_ms.len(),
            measured_duration_seconds: duration,
            stop_reason,
            seed: args.seed,
            algorithmic_operations: operations,
            median_effective_giga_operations_per_second: operations as f64
                / (statistics.median_ms / 1_000.0)
                / 1.0e9,
            algorithmic_operation_semantics: "2*M*N*K divided by full scoped wall time; an end-to-end effective rate, not kernel-only throughput",
            operation_rate_unit: "effective GFLOP/s",
            allocated_input_bytes_per_run: input_bytes,
            allocated_output_bytes_per_run: output_bytes,
            byte_semantics: "allocation sizes only; no memory-bandwidth or physical-traffic claim",
        },
        backend,
        timing_components: timing_components(),
        statistics,
        validation,
        samples_ms,
        device_samples_ms: Vec::new(),
    })
}

#[inline(never)]
fn execute_once(shape: GemmShape, seed: u64) -> Result<GemmData> {
    let mut data = GemmData::new(shape, seed)?;
    let (a, b, c) = data.parts_mut();
    for i in 0..shape.m {
        for p in 0..shape.k {
            let a_value = a[i * shape.k + p];
            for j in 0..shape.n {
                c[i * shape.n + j] += a_value * b[p * shape.n + j];
            }
        }
    }
    black_box(data.output());
    Ok(data)
}

fn timing_components() -> TimingComponents {
    TimingComponents {
        allocation: ComponentScope {
            included: true,
            detail: "fresh Vec allocation for FP32 A, B, and zero-filled C on every sample",
        },
        input_preparation: ComponentScope {
            included: true,
            detail: "deterministic SplitMix64 generation and FP32 materialization of A and B",
        },
        host_to_device_transfer: ComponentScope {
            included: false,
            detail: "not applicable: CPU and host memory only",
        },
        execution: ComponentScope {
            included: true,
            detail: "portable scalar-loop FP32 reference GEMM",
        },
        synchronization: ComponentScope {
            included: true,
            detail: "execution is synchronous; elapsed time is read only after GEMM completes",
        },
        output_consumption: ComponentScope {
            included: true,
            detail: "output slice is passed to black_box before elapsed time is read",
        },
        deallocation: ComponentScope {
            included: false,
            detail: "latest result is retained for validation and each Vec drop occurs outside its sample interval",
        },
        validation: ComponentScope {
            included: false,
            detail: "deterministic FP64 sampled oracle runs after all formal samples",
        },
    }
}

fn operations(shape: GemmShape) -> Result<u128> {
    2_u128
        .checked_mul(shape.m as u128)
        .and_then(|v| v.checked_mul(shape.n as u128))
        .and_then(|v| v.checked_mul(shape.k as u128))
        .ok_or(Error::DimensionOverflow)
}

fn matrix_bytes(rows: usize, columns: usize) -> Result<u128> {
    (rows as u128)
        .checked_mul(columns as u128)
        .and_then(|v| v.checked_mul(4))
        .ok_or(Error::DimensionOverflow)
}

impl EndToEndReport {
    fn print_terminal(&self) {
        println!("PrecisionBench v{}", self.metadata.tool_version);
        println!("{}", self.hardware);
        println!(
            "Workload: end-to-end CPU GEMM M={} N={} K={}",
            self.workload.m, self.workload.n, self.workload.k
        );
        println!("Timing scope: {}", self.backend.timing_scope);
        println!(
            "Median: {:.3} ms | effective {:.3} GFLOP/s",
            self.statistics.median_ms, self.workload.median_effective_giga_operations_per_second
        );
        println!(
            "Validation: passed ({} checked, max abs {:.3e}, max rel {:.3e}, RMSE {:.3e})",
            self.validation.checked_elements,
            self.validation.max_absolute_error,
            self.validation.max_relative_error,
            self.validation.rmse
        );
        println!(
            "NOTE: this end-to-end effective rate is not comparable to kernel-only GEMM throughput."
        );
    }

    fn write_json(&self, path: &Path) -> Result<()> {
        let mut writer = BufWriter::new(File::create(path)?);
        serde_json::to_writer_pretty(&mut writer, self)?;
        writer.write_all(b"\n")?;
        Ok(())
    }

    fn write_csv(&self, path: &Path) -> Result<()> {
        let mut writer = csv::Writer::from_path(path)?;
        writer.write_record([
            "run",
            "end_to_end_wall_latency_ms",
            "workload",
            "backend",
            "timing_scope",
        ])?;
        for (index, sample) in self.samples_ms.iter().enumerate() {
            writer.write_record([
                (index + 1).to_string(),
                format!("{sample:.9}"),
                WORKLOAD_KIND.into(),
                self.backend.name.into(),
                TIMING_SCOPE.into(),
            ])?;
        }
        writer.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_shape_is_valid_and_scope_is_explicit() {
        let data = execute_once(GemmShape { m: 3, n: 5, k: 7 }, 42).unwrap();
        assert_eq!(data.validate().unwrap().checked_elements, 15);
        let scope = timing_components();
        assert!(scope.allocation.included && scope.output_consumption.included);
        assert!(!scope.host_to_device_transfer.included && !scope.validation.included);
    }
}
