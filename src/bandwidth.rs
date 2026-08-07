use std::{hint::black_box, path::Path, time::Instant};

use plotters::prelude::*;
use serde::Serialize;

use crate::{
    benchmark::statistics::Statistics,
    cli::{BandwidthArgs, BandwidthBackendKind, BandwidthOperation},
    error::{Error, Result},
    hardware::HardwareInfo,
    report::ReportMetadata,
};

const DECIMAL_GB: f64 = 1_000_000_000.0;

#[derive(Debug, Serialize)]
pub(crate) struct BandwidthReport {
    metadata: ReportMetadata,
    hardware: HardwareInfo,
    workload: BandwidthWorkload,
    backend: BandwidthBackend,
    statistics: Statistics,
    samples_ms: Vec<f64>,
    device_statistics: Option<Statistics>,
    device_samples_ms: Vec<f64>,
    sample_gb_per_second: Vec<f64>,
    validation: BandwidthValidation,
}

#[derive(Debug, Serialize)]
struct BandwidthValidation {
    status: &'static str,
    method: &'static str,
}

#[derive(Debug, Serialize)]
struct BandwidthWorkload {
    kind: &'static str,
    operation: BandwidthOperation,
    requested_working_set_bytes: usize,
    allocated_working_set_bytes: usize,
    measured_bytes_per_run: u128,
    measured_bytes_definition: &'static str,
    warmup_runs: usize,
    requested_min_runs: usize,
    requested_min_duration_seconds: f64,
    requested_max_runs: usize,
    measured_runs: usize,
    measured_duration_seconds: f64,
    stop_reason: &'static str,
    seed: u64,
    median_gb_per_second: f64,
}

#[derive(Debug, Serialize)]
struct BandwidthBackend {
    name: &'static str,
    device: &'static str,
    execution_mode: &'static str,
    timing_scope: &'static str,
    traffic_scope: &'static str,
}

trait StreamingBackend {
    fn execute(&mut self, operation: BandwidthOperation) -> Result<()>;
    fn device_time_ms(&self) -> Option<f64> {
        None
    }
    fn validate(&self) -> Result<()> {
        Ok(())
    }
    fn descriptor(&self) -> BandwidthBackend;
}

struct StreamingCpu {
    source: Vec<u64>,
    destination: Vec<u64>,
    sequence: u64,
}

impl StreamingCpu {
    fn new(elements: usize, seed: u64) -> Self {
        let source = (0..elements)
            .map(|index| seed.wrapping_add(index as u64).rotate_left(17))
            .collect();
        Self {
            source,
            destination: vec![0; elements],
            sequence: seed,
        }
    }

    fn execute_inner(&mut self, operation: BandwidthOperation) {
        match operation {
            BandwidthOperation::Read => {
                let checksum = self
                    .source
                    .iter()
                    .fold(0_u64, |sum, value| sum.wrapping_add(*value));
                black_box(checksum);
            }
            BandwidthOperation::Write => {
                self.sequence = self.sequence.wrapping_add(1);
                self.destination.fill(self.sequence);
                black_box(self.destination.last());
            }
            BandwidthOperation::Copy => {
                self.destination.copy_from_slice(&self.source);
                black_box(self.destination.last());
            }
        }
    }
}

impl StreamingBackend for StreamingCpu {
    fn execute(&mut self, operation: BandwidthOperation) -> Result<()> {
        self.execute_inner(operation);
        Ok(())
    }

    fn descriptor(&self) -> BandwidthBackend {
        BandwidthBackend {
            name: "cpu-streaming-reference",
            device: "CPU/host-memory",
            execution_mode: "synchronous-streaming-loop",
            timing_scope: "synchronized-wall",
            traffic_scope: "explicit algorithmic bytes; not hardware-counter DRAM traffic",
        }
    }
}

#[cfg(target_os = "macos")]
struct StreamingMetal {
    workload: crate::backend::metal_bandwidth::MetalBandwidth,
    operation: BandwidthOperation,
    last_device_ms: Option<f64>,
}

#[cfg(target_os = "macos")]
impl StreamingBackend for StreamingMetal {
    fn execute(&mut self, operation: BandwidthOperation) -> Result<()> {
        debug_assert_eq!(operation, self.operation);
        self.last_device_ms = self.workload.execute()?;
        Ok(())
    }

    fn device_time_ms(&self) -> Option<f64> {
        self.last_device_ms
    }

    fn validate(&self) -> Result<()> {
        self.workload.validate()
    }

    fn descriptor(&self) -> BandwidthBackend {
        BandwidthBackend {
            name: match self.operation {
                BandwidthOperation::Read => "custom-metal-stream-read",
                BandwidthOperation::Write => "custom-metal-stream-write",
                BandwidthOperation::Copy => "metal-blit-copy",
            },
            device: "GPU/Metal-unified-memory",
            execution_mode: match self.operation {
                BandwidthOperation::Copy => "synchronized-blit-copy",
                BandwidthOperation::Read | BandwidthOperation::Write => {
                    "synchronized-auditable-compute-kernel"
                }
            },
            timing_scope: "synchronized wall; command-buffer device time separately",
            traffic_scope: "explicit source-read plus destination-write bytes; not hardware-counter DRAM traffic",
        }
    }
}

pub fn run(args: BandwidthArgs) -> Result<()> {
    let export_json = args.export_json.clone();
    let export_csv = args.export_csv.clone();
    let export_png = args.export_png.clone();
    let report = measure(args)?;
    report.print_terminal();
    if let Some(path) = export_json {
        report.write_json(&path)?;
        println!("JSON report: {}", path.display());
    }
    if let Some(path) = export_csv {
        report.write_csv(&path)?;
        println!("CSV samples: {}", path.display());
    }
    if let Some(path) = export_png {
        report.write_png(&path)?;
        println!("PNG chart: {}", path.display());
    }
    Ok(())
}

pub(crate) fn measure(args: BandwidthArgs) -> Result<BandwidthReport> {
    validate_plan(args.min_runs, args.max_runs)?;
    let elements = args.bytes.checked_add(7).ok_or(Error::DimensionOverflow)? / 8;
    let allocated_bytes = elements.checked_mul(8).ok_or(Error::DimensionOverflow)?;
    let measured_bytes = measured_bytes(args.operation, allocated_bytes)?;
    let mut kernel = create_backend(args.backend, args.operation, elements, args.seed)?;

    for _ in 0..args.warmup {
        kernel.execute(args.operation)?;
    }

    let mut samples_ms = Vec::with_capacity(args.min_runs.min(args.max_runs));
    let mut accumulated_seconds = 0.0;
    let mut device_samples_ms = Vec::new();
    let mut device_timing_complete = true;
    while samples_ms.len() < args.min_runs || accumulated_seconds < args.min_duration {
        if samples_ms.len() == args.max_runs {
            break;
        }
        let started = Instant::now();
        kernel.execute(args.operation)?;
        let elapsed = started.elapsed().as_secs_f64();
        accumulated_seconds += elapsed;
        samples_ms.push(elapsed * 1_000.0);
        match kernel.device_time_ms() {
            Some(device_ms) if device_timing_complete => device_samples_ms.push(device_ms),
            None => {
                device_timing_complete = false;
                device_samples_ms.clear();
            }
            Some(_) => {}
        }
    }
    kernel.validate()?;
    let stop_reason = if accumulated_seconds >= args.min_duration {
        "minimum-runs-and-duration-satisfied"
    } else {
        "maximum-runs-reached-before-duration"
    };
    let statistics = Statistics::from_milliseconds(&samples_ms)?;
    let sample_gb_per_second = samples_ms
        .iter()
        .map(|milliseconds| throughput(measured_bytes, *milliseconds))
        .collect::<Vec<_>>();
    let report = BandwidthReport {
        metadata: ReportMetadata::now(),
        hardware: HardwareInfo::detect(),
        workload: BandwidthWorkload {
            kind: "streaming-bandwidth",
            operation: args.operation,
            requested_working_set_bytes: args.bytes,
            allocated_working_set_bytes: allocated_bytes,
            measured_bytes_per_run: measured_bytes,
            measured_bytes_definition: measured_bytes_definition(args.operation),
            warmup_runs: args.warmup,
            requested_min_runs: args.min_runs,
            requested_min_duration_seconds: args.min_duration,
            requested_max_runs: args.max_runs,
            measured_runs: samples_ms.len(),
            measured_duration_seconds: accumulated_seconds,
            stop_reason,
            seed: args.seed,
            median_gb_per_second: throughput(measured_bytes, statistics.median_ms),
        },
        backend: kernel.descriptor(),
        statistics,
        samples_ms,
        device_statistics: Statistics::from_milliseconds(&device_samples_ms).ok(),
        device_samples_ms,
        sample_gb_per_second,
        validation: BandwidthValidation {
            status: "passed",
            method: "backend-specific post-sample sentinel/checksum validation",
        },
    };

    Ok(report)
}

impl BandwidthReport {
    fn print_terminal(&self) {
        println!("PrecisionBench v{}", self.metadata.tool_version);
        println!("{}", self.hardware);
        println!(
            "Workload: bandwidth {:?} | working set={} bytes | counted={} bytes/run",
            self.workload.operation,
            self.workload.allocated_working_set_bytes,
            self.workload.measured_bytes_per_run
        );
        if let Some(device) = &self.device_statistics {
            println!(
                "Device command median: {:.3} ms (not wall time)",
                device.median_ms
            );
        }
        println!(
            "Median: {:.3} ms | {:.3} GB/s (explicit counted traffic)",
            self.statistics.median_ms, self.workload.median_gb_per_second
        );
        println!(
            "Samples: {} in {:.3} s | stop={}",
            self.workload.measured_runs,
            self.workload.measured_duration_seconds,
            self.workload.stop_reason
        );
        println!(
            "Traffic definition: {}",
            self.workload.measured_bytes_definition
        );
        println!(
            "NOTE: this workload does not use memory-controller counters; cache, write allocation, and system traffic are not claimed as measured DRAM bytes."
        );
    }

    fn write_json(&self, path: &Path) -> Result<()> {
        let writer = std::io::BufWriter::new(std::fs::File::create(path)?);
        serde_json::to_writer_pretty(writer, self)?;
        Ok(())
    }

    fn write_csv(&self, path: &Path) -> Result<()> {
        let mut writer = csv::Writer::from_path(path)?;
        writer.write_record([
            "run",
            "latency_ms",
            "counted_gb_per_second",
            "operation",
            "measured_bytes_per_run",
            "timing_scope",
            "device_latency_ms",
        ])?;
        for (index, (latency, throughput)) in self
            .samples_ms
            .iter()
            .zip(&self.sample_gb_per_second)
            .enumerate()
        {
            writer.write_record([
                (index + 1).to_string(),
                format!("{latency:.9}"),
                format!("{throughput:.9}"),
                format!("{:?}", self.workload.operation).to_lowercase(),
                self.workload.measured_bytes_per_run.to_string(),
                self.backend.timing_scope.to_owned(),
                self.device_samples_ms
                    .get(index)
                    .map(|value| format!("{value:.9}"))
                    .unwrap_or_default(),
            ])?;
        }
        writer.flush()?;
        Ok(())
    }

    fn write_png(&self, path: &Path) -> Result<()> {
        let root = BitMapBackend::new(path, (1200, 675)).into_drawing_area();
        root.fill(&WHITE).map_err(plot_error)?;
        let maximum = self
            .sample_gb_per_second
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            .max(1.0);
        // Font-independent output is deterministic in headless CI. JSON/CSV carry
        // the values, units, and complete axis semantics for this derived view.
        let bounds = (70, 35, 1170, 625);
        root.draw(&Rectangle::new(
            [(bounds.0, bounds.1), (bounds.2, bounds.3)],
            BLACK,
        ))
        .map_err(plot_error)?;
        let last = self.sample_gb_per_second.len().saturating_sub(1).max(1) as f64;
        let points = self
            .sample_gb_per_second
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let x = bounds.0 + ((bounds.2 - bounds.0) as f64 * index as f64 / last) as i32;
                let y =
                    bounds.3 - ((bounds.3 - bounds.1) as f64 * (*value / (maximum * 1.1))) as i32;
                (x, y)
            })
            .collect::<Vec<_>>();
        root.draw(&PathElement::new(points, BLUE.stroke_width(3)))
            .map_err(plot_error)?;
        root.present().map_err(plot_error)?;
        Ok(())
    }
}

fn create_backend(
    requested: BandwidthBackendKind,
    operation: BandwidthOperation,
    elements: usize,
    seed: u64,
) -> Result<Box<dyn StreamingBackend>> {
    match requested {
        BandwidthBackendKind::CpuReference => Ok(Box::new(StreamingCpu::new(elements, seed))),
        BandwidthBackendKind::Auto => create_auto_backend(operation, elements, seed),
        BandwidthBackendKind::Metal => create_metal_backend(operation, elements, seed),
    }
}

#[cfg(target_os = "macos")]
fn create_auto_backend(
    operation: BandwidthOperation,
    elements: usize,
    seed: u64,
) -> Result<Box<dyn StreamingBackend>> {
    create_metal_backend(operation, elements, seed)
}

#[cfg(not(target_os = "macos"))]
fn create_auto_backend(
    _operation: BandwidthOperation,
    elements: usize,
    seed: u64,
) -> Result<Box<dyn StreamingBackend>> {
    Ok(Box::new(StreamingCpu::new(elements, seed)))
}

#[cfg(target_os = "macos")]
fn create_metal_backend(
    operation: BandwidthOperation,
    elements: usize,
    seed: u64,
) -> Result<Box<dyn StreamingBackend>> {
    Ok(Box::new(StreamingMetal {
        workload: crate::backend::metal_bandwidth::MetalBandwidth::new(operation, elements, seed)?,
        operation,
        last_device_ms: None,
    }))
}

#[cfg(not(target_os = "macos"))]
fn create_metal_backend(
    _operation: BandwidthOperation,
    _elements: usize,
    _seed: u64,
) -> Result<Box<dyn StreamingBackend>> {
    Err(Error::UnsupportedBandwidthBackend {
        backend: BandwidthBackendKind::Metal,
        reason: "Metal is only available on macOS",
    })
}

fn validate_plan(min_runs: usize, max_runs: usize) -> Result<()> {
    if max_runs < min_runs {
        Err(Error::InvalidConfiguration(format!(
            "max-runs ({max_runs}) must be greater than or equal to min-runs ({min_runs})"
        )))
    } else {
        Ok(())
    }
}

fn measured_bytes(operation: BandwidthOperation, allocated_bytes: usize) -> Result<u128> {
    let multiplier = if operation == BandwidthOperation::Copy {
        2
    } else {
        1
    };
    (allocated_bytes as u128)
        .checked_mul(multiplier)
        .ok_or(Error::DimensionOverflow)
}

fn measured_bytes_definition(operation: BandwidthOperation) -> &'static str {
    match operation {
        BandwidthOperation::Read => "one explicit source read per u64 element",
        BandwidthOperation::Write => "one explicit destination write per u64 element",
        BandwidthOperation::Copy => {
            "one explicit source read plus one destination write per u64 element"
        }
    }
}

fn throughput(bytes: u128, milliseconds: f64) -> f64 {
    bytes as f64 / (milliseconds / 1_000.0) / DECIMAL_GB
}

fn plot_error<E: std::fmt::Display>(error: E) -> Error {
    Error::Plot(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_counts_a_read_and_a_write() {
        assert_eq!(
            measured_bytes(BandwidthOperation::Copy, 1024).unwrap(),
            2048
        );
        assert_eq!(
            measured_bytes(BandwidthOperation::Read, 1024).unwrap(),
            1024
        );
    }

    #[test]
    fn decimal_throughput_uses_counted_bytes() {
        assert!((throughput(1_000_000_000, 500.0) - 2.0).abs() < f64::EPSILON);
    }
}
