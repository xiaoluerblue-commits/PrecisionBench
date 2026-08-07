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

const CPU_WORKLOAD_KIND: &str = "end-to-end-cpu-gemm";
const CPU_TIMING_SCOPE: &str = "synchronous wall: allocate A/B/C + deterministic FP32 input generation + CPU reference GEMM + output consumption; excludes deallocation and validation";
#[cfg(target_os = "macos")]
const METAL_WORKLOAD_KIND: &str = "end-to-end-metal-gemm";
#[cfg(target_os = "macos")]
const METAL_TIMING_SCOPE: &str = "synchronized wall: fresh host A/B/C preparation + shared Metal A/B/C allocation + host copies into A/B/C resources + encode/submit/wait + shared C copy to host + output consumption; excludes pipeline compilation, resource deallocation, and validation";

#[derive(Debug, Serialize)]
pub(crate) struct EndToEndReport {
    metadata: ReportMetadata,
    hardware: HardwareInfo,
    workload: EndToEndWorkload,
    backend: EndToEndBackend,
    comparison_key: ComparisonKey,
    timing_components: TimingComponents,
    statistics: Statistics,
    device_statistics: Option<Statistics>,
    validation: Validation,
    samples_ms: Vec<f64>,
    device_samples_ms: Vec<f64>,
    device_sample_semantics: &'static str,
    device_timing_status: &'static str,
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
    host_allocation_bytes_per_run: u128,
    #[serde(skip_serializing_if = "Option::is_none")]
    metal_shared_allocation_bytes_per_run: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    host_to_shared_copy_bytes_per_run: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    shared_to_host_copy_bytes_per_run: Option<u128>,
    byte_semantics: &'static str,
    unified_memory_transfer_semantics: &'static str,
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

pub(crate) fn measure(args: EndToEndArgs) -> Result<EndToEndReport> {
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

    let mut executor = Executor::new(args.backend, shape)?;
    for _ in 0..args.warmup {
        let _ = executor.execute(shape, args.seed)?;
    }
    let mut samples_ms = Vec::with_capacity(args.min_runs.min(args.max_runs));
    let mut device_samples = Vec::with_capacity(args.min_runs.min(args.max_runs));
    let mut duration = 0.0;
    let mut latest = None;
    while samples_ms.len() < args.min_runs || duration < args.min_duration {
        if samples_ms.len() == args.max_runs {
            break;
        }
        let started = Instant::now();
        let sample = executor.execute(shape, args.seed)?;
        let seconds = started.elapsed().as_secs_f64();
        samples_ms.push(seconds * 1_000.0);
        device_samples.push(sample.device_ms);
        duration += seconds;
        latest = Some(sample.data);
        // Any per-run Metal resources retained by `sample` are released only after
        // elapsed time has been read. Resource deallocation is therefore excluded.
        #[cfg(target_os = "macos")]
        drop(sample.keepalive);
    }
    let validation = latest.ok_or(Error::EmptySamples)?.validate()?;
    let statistics = Statistics::from_milliseconds(&samples_ms)?;
    let stop_reason = if duration >= args.min_duration {
        "minimum-runs-and-duration-satisfied"
    } else {
        "maximum-runs-reached-before-duration"
    };
    let semantics = executor.semantics();
    let backend = EndToEndBackend {
        requested: args.backend,
        name: semantics.name,
        device: semantics.device,
        storage_datatype: "FP32",
        activation_datatype: "FP32",
        compute_datatype: "FP32",
        accumulator_datatype: "FP32",
        execution_mode: semantics.execution_mode,
        timing_scope: semantics.timing_scope,
    };
    let comparison_key = ComparisonKey {
        workload: semantics.workload_kind.into(),
        timing_scope: semantics.timing_scope.into(),
        backend: backend.name.into(),
        storage_datatype: backend.storage_datatype.into(),
        activation_datatype: backend.activation_datatype.into(),
        compute_datatype: backend.compute_datatype.into(),
        accumulator_datatype: backend.accumulator_datatype.into(),
        algorithmic_operation_semantics: "2*M*N*K divided by full scoped wall time; an end-to-end effective rate, not kernel-only throughput".into(),
        operation_rate_unit: "effective GFLOP/s".into(),
        quantization: None,
    };
    let complete_device_samples = device_samples.iter().all(Option::is_some);
    let device_samples_ms = if complete_device_samples {
        device_samples.into_iter().flatten().collect()
    } else {
        Vec::new()
    };
    let device_statistics = Statistics::from_milliseconds(&device_samples_ms).ok();
    Ok(EndToEndReport {
        metadata: ReportMetadata::now(),
        hardware: HardwareInfo::detect(),
        comparison_key,
        workload: EndToEndWorkload {
            kind: semantics.workload_kind,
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
            host_allocation_bytes_per_run: input_bytes + output_bytes,
            metal_shared_allocation_bytes_per_run: (args.backend == EndToEndBackendKind::MetalFp32)
                .then_some(input_bytes + output_bytes),
            host_to_shared_copy_bytes_per_run: (args.backend == EndToEndBackendKind::MetalFp32)
                .then_some(input_bytes + output_bytes),
            shared_to_host_copy_bytes_per_run: (args.backend == EndToEndBackendKind::MetalFp32)
                .then_some(output_bytes),
            byte_semantics: "explicit host/shared object allocation and CPU copy sizes only; no memory-bandwidth, DMA, PCIe, or physical-DRAM-traffic claim",
            unified_memory_transfer_semantics: semantics.unified_memory_transfer_semantics,
        },
        backend,
        timing_components: timing_components(args.backend),
        statistics,
        device_statistics,
        validation,
        samples_ms,
        device_samples_ms,
        device_sample_semantics: semantics.device_sample_semantics,
        device_timing_status: if complete_device_samples {
            semantics.complete_device_timing_status
        } else {
            semantics.incomplete_device_timing_status
        },
    })
}

#[inline(never)]
fn execute_cpu_once(shape: GemmShape, seed: u64) -> Result<GemmData> {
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

fn timing_components(backend: EndToEndBackendKind) -> TimingComponents {
    if backend == EndToEndBackendKind::MetalFp32 {
        return TimingComponents {
            allocation: ComponentScope {
                included: true,
                detail: "fresh host FP32 A/B/C Vecs and fresh shared Metal A/B/C resources on every sample",
            },
            input_preparation: ComponentScope {
                included: true,
                detail: "deterministic SplitMix64 generation and FP32 materialization of host A/B plus zero-filled host C",
            },
            host_to_device_transfer: ComponentScope {
                included: true,
                detail: "CPU copies host A/B and zero C into newly allocated StorageModeShared Metal resources; on unified memory this is resource population, not a discrete-GPU DMA claim",
            },
            execution: ComponentScope {
                included: true,
                detail: "encode, commit, and execute the custom scalar FP32 Metal GEMM kernel; pipeline compilation is excluded",
            },
            synchronization: ComponentScope {
                included: true,
                detail: "wait_until_completed and command-buffer completion-status check occur before wall time is read",
            },
            output_consumption: ComponentScope {
                included: true,
                detail: "completed shared C contents are copied into the fresh host C Vec and passed to black_box",
            },
            deallocation: ComponentScope {
                included: false,
                detail: "latest host data and Metal buffers are retained through validation; resource and Vec drops occur outside the sample interval",
            },
            validation: ComponentScope {
                included: false,
                detail: "deterministic FP64 sampled oracle runs after all formal samples",
            },
        };
    }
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

struct ExecutionSample {
    data: GemmData,
    device_ms: Option<f64>,
    #[cfg(target_os = "macos")]
    keepalive: Option<metal_end_to_end::MetalResources>,
}

struct BackendSemantics {
    workload_kind: &'static str,
    name: &'static str,
    device: &'static str,
    execution_mode: &'static str,
    timing_scope: &'static str,
    unified_memory_transfer_semantics: &'static str,
    device_sample_semantics: &'static str,
    complete_device_timing_status: &'static str,
    incomplete_device_timing_status: &'static str,
}

enum Executor {
    Cpu,
    #[cfg(target_os = "macos")]
    Metal(metal_end_to_end::MetalExecutor),
}

impl Executor {
    fn new(kind: EndToEndBackendKind, shape: GemmShape) -> Result<Self> {
        #[cfg(not(target_os = "macos"))]
        let _ = shape;
        match kind {
            EndToEndBackendKind::CpuReference => Ok(Self::Cpu),
            EndToEndBackendKind::MetalFp32 => {
                #[cfg(target_os = "macos")]
                {
                    Ok(Self::Metal(metal_end_to_end::MetalExecutor::new(shape)?))
                }
                #[cfg(not(target_os = "macos"))]
                {
                    Err(Error::UnsupportedEndToEndBackend {
                        backend: kind,
                        reason: "Metal FP32 end-to-end is only available on macOS",
                    })
                }
            }
        }
    }

    fn execute(&mut self, shape: GemmShape, seed: u64) -> Result<ExecutionSample> {
        match self {
            Self::Cpu => Ok(ExecutionSample {
                data: execute_cpu_once(shape, seed)?,
                device_ms: None,
                #[cfg(target_os = "macos")]
                keepalive: None,
            }),
            #[cfg(target_os = "macos")]
            Self::Metal(executor) => executor.execute(shape, seed),
        }
    }

    fn semantics(&self) -> BackendSemantics {
        match self {
            Self::Cpu => BackendSemantics {
                workload_kind: CPU_WORKLOAD_KIND,
                name: "cpu-reference-end-to-end",
                device: "CPU/host-memory",
                execution_mode: "allocate-generate-synchronous-reference-gemm-consume",
                timing_scope: CPU_TIMING_SCOPE,
                unified_memory_transfer_semantics: "not applicable: CPU execution uses host memory and has no device resource",
                device_sample_semantics: "not applicable: CPU reference exposes no separate device clock",
                complete_device_timing_status: "not-applicable",
                incomplete_device_timing_status: "not-applicable",
            },
            #[cfg(target_os = "macos")]
            Self::Metal(_) => BackendSemantics {
                workload_kind: METAL_WORKLOAD_KIND,
                name: "custom-metal-fp32-end-to-end",
                device: "GPU/Metal unified-memory shared resources",
                execution_mode: "fresh-host-and-shared-resources-upload-custom-kernel-readback-consume",
                timing_scope: METAL_TIMING_SCOPE,
                unified_memory_transfer_semantics: "StorageModeShared resource population/readback CPU copies on unified memory; bytes describe object sizes and no PCIe, DMA, DRAM-traffic, or bandwidth claim is made",
                device_sample_semantics: "command-buffer GPUStartTime to GPUEndTime; excludes host preparation, resource allocation/population, encode/submit overhead, wait overhead, and host readback copy",
                complete_device_timing_status: "complete-command-buffer-timestamps",
                incomplete_device_timing_status: "unavailable-or-incomplete-command-buffer-timestamps",
            },
        }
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
            "Workload: {} M={} N={} K={}",
            self.workload.kind, self.workload.m, self.workload.n, self.workload.k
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
                self.workload.kind.into(),
                self.backend.name.into(),
                self.backend.timing_scope.into(),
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
        let data = execute_cpu_once(GemmShape { m: 3, n: 5, k: 7 }, 42).unwrap();
        assert_eq!(data.validate().unwrap().checked_elements, 15);
        let scope = timing_components(EndToEndBackendKind::CpuReference);
        assert!(scope.allocation.included && scope.output_consumption.included);
        assert!(!scope.host_to_device_transfer.included && !scope.validation.included);
    }
}

#[cfg(target_os = "macos")]
mod metal_end_to_end {
    use std::{ffi::c_void, hint::black_box, mem::size_of, slice};

    use metal::{
        CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
    };

    use super::{ExecutionSample, GemmData, GemmShape};
    use crate::{
        backend::metal::{GemmDimensions, SOURCE, device_elapsed_ms, ensure_completed},
        error::{Error, Result},
    };

    pub(super) struct MetalResources {
        _a: metal::Buffer,
        _b: metal::Buffer,
        _c: metal::Buffer,
    }

    pub(super) struct MetalExecutor {
        device: Device,
        queue: CommandQueue,
        pipeline: ComputePipelineState,
        dimensions: GemmDimensions,
        grid: MTLSize,
    }

    impl MetalExecutor {
        pub(super) fn new(shape: GemmShape) -> Result<Self> {
            let dimensions = GemmDimensions {
                m: shape.m.try_into().map_err(|_| dimension_error())?,
                n: shape.n.try_into().map_err(|_| dimension_error())?,
                k: shape.k.try_into().map_err(|_| dimension_error())?,
            };
            let device = Device::system_default()
                .ok_or_else(|| Error::Metal("no system-default Metal device".into()))?;
            // Compilation and pipeline creation intentionally happen once, before warm-up
            // and before every formal wall-time interval.
            let library = device
                .new_library_with_source(SOURCE, &CompileOptions::new())
                .map_err(|error| Error::Metal(format!("shader compilation: {error}")))?;
            let function = library
                .get_function("gemm_fp32", None)
                .map_err(|error| Error::Metal(format!("kernel lookup: {error}")))?;
            let pipeline = device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|error| Error::Metal(format!("pipeline creation: {error}")))?;
            let queue = device.new_command_queue();
            Ok(Self {
                device,
                queue,
                pipeline,
                dimensions,
                grid: MTLSize {
                    width: shape.n as u64,
                    height: shape.m as u64,
                    depth: 1,
                },
            })
        }

        #[inline(never)]
        pub(super) fn execute(&mut self, shape: GemmShape, seed: u64) -> Result<ExecutionSample> {
            // These are deliberately fresh for every invocation. GemmData allocates and
            // materializes host A/B and zero-filled C.
            let mut data = GemmData::new(shape, seed)?;
            let (host_a, host_b) = data.inputs();
            let a = buffer_from_slice(&self.device, host_a)?;
            let b = buffer_from_slice(&self.device, host_b)?;
            let c = buffer_from_slice(&self.device, data.output())?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline);
            encoder.set_buffer(0, Some(&a), 0);
            encoder.set_buffer(1, Some(&b), 0);
            encoder.set_buffer(2, Some(&c), 0);
            encoder.set_bytes(
                3,
                size_of::<GemmDimensions>() as u64,
                (&raw const self.dimensions).cast::<c_void>(),
            );
            encoder.dispatch_threads(
                self.grid,
                MTLSize {
                    width: 16,
                    height: 16,
                    depth: 1,
                },
            );
            encoder.end_encoding();
            command_buffer.commit();
            command_buffer.wait_until_completed();
            ensure_completed(command_buffer)?;
            let device_ms = device_elapsed_ms(command_buffer);

            let count = data.output().len();
            // SAFETY: the command buffer completed and c remains a live shared buffer
            // containing exactly count f32 values.
            let shared_output = unsafe { slice::from_raw_parts(c.contents().cast::<f32>(), count) };
            let (_, _, host_c) = data.parts_mut();
            host_c.copy_from_slice(shared_output);
            black_box(&*host_c);

            Ok(ExecutionSample {
                data,
                device_ms,
                keepalive: Some(MetalResources {
                    _a: a,
                    _b: b,
                    _c: c,
                }),
            })
        }
    }

    fn buffer_from_slice<T>(device: &Device, values: &[T]) -> Result<metal::Buffer> {
        let bytes = std::mem::size_of_val(values);
        let length = u64::try_from(bytes).map_err(|_| Error::DimensionOverflow)?;
        Ok(device.new_buffer_with_data(
            values.as_ptr().cast::<c_void>(),
            length,
            MTLResourceOptions::StorageModeShared,
        ))
    }

    fn dimension_error() -> Error {
        Error::InvalidConfiguration("Metal dimensions must fit in a uint32".into())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn fresh_resource_path_validates_odd_non_tile_shape() {
            let shape = GemmShape { m: 7, n: 9, k: 5 };
            let mut executor = MetalExecutor::new(shape).unwrap();
            let sample = executor.execute(shape, 0x5eed).unwrap();
            assert_eq!(sample.data.validate().unwrap().checked_elements, 63);
        }
    }
}
