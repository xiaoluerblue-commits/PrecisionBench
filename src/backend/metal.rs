use std::{ffi::c_void, mem::size_of, slice};

use foreign_types::ForeignTypeRef;
use half::{bf16, f16};
use metal::{
    Buffer, CommandBuffer, CommandBufferRef, CommandQueue, CompileOptions, ComputePipelineState,
    Device, MTLCommandBufferStatus, MTLResourceOptions, MTLSize,
};

use super::{BackendDescriptor, GemmBackend, GemmShape, Validation, data::GemmData};
use crate::error::{Error, Result};

pub(crate) const SOURCE: &str = include_str!("../../shaders/gemm_fp32.metal");
const BF16_SOURCE: &str = include_str!("../../shaders/gemm_bf16_fp32.metal");

#[link(name = "objc")]
unsafe extern "C" {
    fn sel_registerName(name: *const i8) -> *const c_void;
    fn objc_msgSend();
}

#[repr(C)]
pub(crate) struct GemmDimensions {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
}

#[derive(Clone, Copy)]
enum Precision {
    Fp32,
    Fp16Fp32Accumulate,
    Bf16StorageFp32Compute,
}

struct MetalGemm {
    data: GemmData,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
    a: Buffer,
    b: Buffer,
    c: Buffer,
    dimensions: GemmDimensions,
    grid: MTLSize,
    execution: MetalExecutionState,
    precision: Precision,
}

impl MetalGemm {
    fn new(shape: GemmShape, seed: u64, precision: Precision) -> Result<Self> {
        let data = match precision {
            Precision::Fp32 => GemmData::new(shape, seed)?,
            Precision::Fp16Fp32Accumulate => GemmData::new_fp16_rounded(shape, seed)?,
            Precision::Bf16StorageFp32Compute => GemmData::new_bf16_rounded(shape, seed)?,
        };
        Self::new_with_data(data, precision)
    }

    fn new_with_data(data: GemmData, precision: Precision) -> Result<Self> {
        let shape = data.shape();
        let dimensions = GemmDimensions {
            m: shape.m.try_into().map_err(|_| dimension_error())?,
            n: shape.n.try_into().map_err(|_| dimension_error())?,
            k: shape.k.try_into().map_err(|_| dimension_error())?,
        };
        let device = Device::system_default()
            .ok_or_else(|| Error::Metal("no system-default Metal device".into()))?;
        let options = CompileOptions::new();
        if matches!(precision, Precision::Bf16StorageFp32Compute) {
            options.set_language_version(metal::MTLLanguageVersion::V3_1);
        }
        let library = device
            .new_library_with_source(
                if matches!(precision, Precision::Bf16StorageFp32Compute) {
                    BF16_SOURCE
                } else {
                    SOURCE
                },
                &options,
            )
            .map_err(|error| {
                if matches!(precision, Precision::Bf16StorageFp32Compute) {
                    let _ = error;
                    Error::UnsupportedBackend {
                        backend: crate::cli::BackendKind::MetalBf16Fp32,
                        reason: "current device/compiler rejected the MSL 3.1 bfloat GEMM probe; run `precision-bench info --json` for the runtime compiler diagnostic",
                    }
                } else {
                    Error::Metal(format!("shader compilation: {error}"))
                }
            })?;
        let function_name = match precision {
            Precision::Fp32 => "gemm_fp32",
            Precision::Fp16Fp32Accumulate => "gemm_fp16_fp32_accumulate",
            Precision::Bf16StorageFp32Compute => "gemm_bf16_storage_fp32_compute",
        };
        let function = library.get_function(function_name, None).map_err(|error| {
            if matches!(precision, Precision::Bf16StorageFp32Compute) {
                Error::UnsupportedBackend {
                    backend: crate::cli::BackendKind::MetalBf16Fp32,
                    reason: "the MSL 3.1 bfloat library did not expose the required GEMM function",
                }
            } else {
                Error::Metal(format!("kernel lookup: {error}"))
            }
        })?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|error| {
                if matches!(precision, Precision::Bf16StorageFp32Compute) {
                    Error::UnsupportedBackend {
                        backend: crate::cli::BackendKind::MetalBf16Fp32,
                        reason: "current device rejected creation of the MSL 3.1 bfloat GEMM pipeline",
                    }
                } else {
                    Error::Metal(format!("pipeline creation: {error}"))
                }
            })?;
        let queue = device.new_command_queue();
        let (a_data, b_data) = data.inputs();
        let (a, b) = match precision {
            Precision::Fp32 => (
                buffer_from_slice(&device, a_data),
                buffer_from_slice(&device, b_data),
            ),
            Precision::Fp16Fp32Accumulate => {
                let a = a_data
                    .iter()
                    .copied()
                    .map(f16::from_f32)
                    .collect::<Vec<_>>();
                let b = b_data
                    .iter()
                    .copied()
                    .map(f16::from_f32)
                    .collect::<Vec<_>>();
                (
                    buffer_from_slice(&device, &a),
                    buffer_from_slice(&device, &b),
                )
            }
            Precision::Bf16StorageFp32Compute => {
                let a = a_data
                    .iter()
                    .copied()
                    .map(bf16::from_f32)
                    .collect::<Vec<_>>();
                let b = b_data
                    .iter()
                    .copied()
                    .map(bf16::from_f32)
                    .collect::<Vec<_>>();
                (
                    buffer_from_slice(&device, &a),
                    buffer_from_slice(&device, &b),
                )
            }
        };
        let c = device.new_buffer(
            byte_len::<f32>(
                shape
                    .m
                    .checked_mul(shape.n)
                    .ok_or(Error::DimensionOverflow)?,
            )?,
            MTLResourceOptions::StorageModeShared,
        );
        Ok(Self {
            data,
            queue,
            pipeline,
            a,
            b,
            c,
            dimensions,
            grid: MTLSize {
                width: shape.n as u64,
                height: shape.m as u64,
                depth: 1,
            },
            execution: MetalExecutionState::default(),
            precision,
        })
    }

    fn execute(&mut self) -> Result<()> {
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.pipeline);
        encoder.set_buffer(0, Some(&self.a), 0);
        encoder.set_buffer(1, Some(&self.b), 0);
        encoder.set_buffer(2, Some(&self.c), 0);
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
        self.execution.commit(command_buffer)
    }

    fn synchronize(&mut self) -> Result<()> {
        self.execution.synchronize()
    }

    fn validate(&self) -> Result<Validation> {
        let count = self.data.output().len();
        // SAFETY: c is a live shared buffer containing count f32 values after completion.
        let output = unsafe { slice::from_raw_parts(self.c.contents().cast::<f32>(), count) };
        match self.precision {
            Precision::Fp32 => self.data.validate_output(output),
            // FP16 products (not just operands) are rounded; this fixed tolerance is
            // intentionally looser than FP32 and is exercised with odd dimensions.
            Precision::Fp16Fp32Accumulate => {
                // A half multiplication rounds by at most roughly 2^-12 at this
                // input scale. The conservative absolute bound grows with K;
                // the relative branch remains the normal acceptance criterion.
                self.data.validate_output_with_tolerance(
                    output,
                    3.0e-2,
                    2.5e-4 * f64::from(self.dimensions.k),
                    "FP16/FP32-accumulate",
                )
            }
            Precision::Bf16StorageFp32Compute => self.data.validate_output_with_tolerance(
                output,
                2.0e-3,
                1.0e-5 * f64::from(self.dimensions.k),
                "BF16-storage/FP32-compute",
            ),
        }
    }
}

/// A deliberately simple, auditable Metal FP32 baseline, not an MPS peak path.
pub struct MetalFp32(MetalGemm);

impl MetalFp32 {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        Ok(Self(MetalGemm::new(shape, seed, Precision::Fp32)?))
    }
}

/// FP16 storage and multiplication with explicit FP32 accumulation.
pub struct MetalFp16Fp32(MetalGemm);

impl MetalFp16Fp32 {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        Ok(Self(MetalGemm::new(
            shape,
            seed,
            Precision::Fp16Fp32Accumulate,
        )?))
    }
}

/// BF16 storage operands explicitly converted to FP32 before FP32 FMA.
/// Pipeline construction itself is the runtime MSL 3.1 bfloat capability gate.
pub struct MetalBf16Fp32(MetalGemm);

impl MetalBf16Fp32 {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        Ok(Self(MetalGemm::new(
            shape,
            seed,
            Precision::Bf16StorageFp32Compute,
        )?))
    }
}

macro_rules! impl_backend {
    ($type:ty, $name:literal, $storage:literal, $activation:literal, $compute:literal, $accumulator:literal) => {
        impl GemmBackend for $type {
            fn descriptor(&self) -> BackendDescriptor {
                BackendDescriptor {
                    workload_kind: super::WorkloadKind::DenseGemm,
                    name: $name,
                    device: "GPU/Metal",
                    storage_datatype: $storage,
                    activation_datatype: $activation,
                    compute_datatype: $compute,
                    accumulator_datatype: $accumulator,
                    execution_mode: "custom-kernel",
                    timing_scope: "synchronized wall; device time reported separately",
                    algorithmic_operation_semantics: super::FLOAT_GEMM_SEMANTICS,
                    operation_rate_unit: "GFLOP/s",
                }
            }

            fn execute(&mut self) -> Result<()> {
                self.0.execute()
            }

            fn synchronize(&mut self) -> Result<()> {
                self.0.synchronize()
            }

            fn device_time_ms(&self) -> Option<f64> {
                self.0.execution.device_time_ms()
            }

            fn validate(&self) -> Result<Validation> {
                self.0.validate()
            }
        }
    };
}

impl_backend!(
    MetalFp32,
    "custom-metal-fp32",
    "FP32",
    "FP32",
    "FP32",
    "FP32"
);
impl_backend!(
    MetalFp16Fp32,
    "custom-metal-fp16-fp32-accumulate",
    "FP16",
    "FP16",
    "FP16",
    "FP32"
);
impl GemmBackend for MetalBf16Fp32 {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            workload_kind: super::WorkloadKind::DenseGemm,
            name: "custom-metal-bf16-storage-fp32-compute",
            device: "GPU/Metal",
            storage_datatype: "BF16",
            activation_datatype: "BF16",
            compute_datatype: "FP32 (explicit conversion from BF16)",
            accumulator_datatype: "FP32",
            execution_mode: "emulated/conversion-path custom-kernel; not native BF16 arithmetic",
            timing_scope: "synchronized wall; device time reported separately",
            algorithmic_operation_semantics: super::FLOAT_GEMM_SEMANTICS,
            operation_rate_unit: "GFLOP/s",
        }
    }

    fn execute(&mut self) -> Result<()> {
        self.0.execute()
    }

    fn synchronize(&mut self) -> Result<()> {
        self.0.synchronize()
    }

    fn device_time_ms(&self) -> Option<f64> {
        self.0.execution.device_time_ms()
    }

    fn validate(&self) -> Result<Validation> {
        self.0.validate()
    }
}

pub(crate) fn ensure_completed(buffer: &CommandBufferRef) -> Result<()> {
    match buffer.status() {
        MTLCommandBufferStatus::Completed => Ok(()),
        status => Err(Error::Metal(format!(
            "command buffer did not complete successfully (status: {status:?})"
        ))),
    }
}

pub(crate) fn device_elapsed_ms(buffer: &CommandBufferRef) -> Option<f64> {
    let start = command_buffer_timestamp(buffer, c"GPUStartTime");
    let end = command_buffer_timestamp(buffer, c"GPUEndTime");
    (start.is_finite() && end.is_finite() && end >= start && start > 0.0)
        .then_some((end - start) * 1_000.0)
}

#[derive(Default)]
pub(crate) struct MetalExecutionState {
    pending: Option<CommandBuffer>,
    last_device_ms: Option<f64>,
}

impl MetalExecutionState {
    pub(crate) fn commit(&mut self, buffer: &CommandBufferRef) -> Result<()> {
        if self.pending.is_some() {
            return Err(Error::InvalidConfiguration(
                "backend execute called before synchronizing the previous Metal command buffer"
                    .into(),
            ));
        }
        self.last_device_ms = None;
        let owned = buffer.to_owned();
        buffer.commit();
        self.pending = Some(owned);
        Ok(())
    }

    pub(crate) fn synchronize(&mut self) -> Result<()> {
        let buffer = self.pending.take().ok_or_else(|| {
            Error::InvalidConfiguration(
                "backend synchronize called without a pending Metal command buffer".into(),
            )
        })?;
        buffer.wait_until_completed();
        ensure_completed(&buffer)?;
        self.last_device_ms = device_elapsed_ms(&buffer);
        Ok(())
    }

    pub(crate) fn device_time_ms(&self) -> Option<f64> {
        self.last_device_ms
    }
}

fn command_buffer_timestamp(buffer: &CommandBufferRef, selector: &std::ffi::CStr) -> f64 {
    type TimestampMessage = unsafe extern "C" fn(*mut c_void, *const c_void) -> f64;
    // metal-rs 0.33 does not expose these public readonly properties.
    unsafe {
        let selector = sel_registerName(selector.as_ptr());
        let message: TimestampMessage = std::mem::transmute(objc_msgSend as *const ());
        message(buffer.as_ptr().cast::<c_void>(), selector)
    }
}

fn buffer_from_slice<T>(device: &Device, values: &[T]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr().cast::<c_void>(),
        std::mem::size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn byte_len<T>(elements: usize) -> Result<u64> {
    elements
        .checked_mul(size_of::<T>())
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or(Error::DimensionOverflow)
}

fn dimension_error() -> Error {
    Error::InvalidConfiguration("Metal dimensions must fit in a uint32".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_time_is_exposed_only_after_synchronization() {
        let mut backend = MetalFp32::new(GemmShape { m: 3, n: 5, k: 7 }, 9).unwrap();
        assert!(backend.synchronize().is_err());
        backend.execute().unwrap();
        assert!(backend.device_time_ms().is_none());
        assert!(backend.execute().is_err());
        backend.synchronize().unwrap();
        assert!(backend.synchronize().is_err());
    }
    use crate::backend::data::validate_special_output;

    #[test]
    fn fp32_validates_odd_non_tile_aligned_shape() {
        let mut backend = MetalFp32::new(GemmShape { m: 7, n: 9, k: 5 }, 0x5eed).unwrap();
        backend.execute().unwrap();
        backend.synchronize().unwrap();
        assert!(backend.validate().unwrap().max_relative_error <= 2.0e-3);
    }

    #[test]
    fn fp16_validates_odd_non_tile_aligned_shape() {
        let mut backend = MetalFp16Fp32::new(GemmShape { m: 7, n: 9, k: 5 }, 0x5eed).unwrap();
        backend.execute().unwrap();
        backend.synchronize().unwrap();
        assert!(backend.validate().unwrap().max_relative_error <= 3.0e-2);
    }

    #[test]
    fn bf16_storage_fp32_compute_validates_odd_non_tile_aligned_shape() {
        let mut backend = MetalBf16Fp32::new(GemmShape { m: 7, n: 9, k: 5 }, 0x5eed).unwrap();
        backend.execute().unwrap();
        backend.synchronize().unwrap();
        assert!(backend.validate().unwrap().max_relative_error <= 2.0e-3);
    }

    fn special_data(precision: Precision) -> GemmData {
        let shape = GemmShape { m: 5, n: 5, k: 3 };
        let extreme = match precision {
            Precision::Fp32 => f32::MAX,
            Precision::Fp16Fp32Accumulate => f16::MAX.to_f32(),
            Precision::Bf16StorageFp32Compute => bf16::MAX.to_f32(),
        };
        let transform = |value| match precision {
            Precision::Fp32 => value,
            Precision::Fp16Fp32Accumulate => f16::from_f32(value).to_f32(),
            Precision::Bf16StorageFp32Compute => bf16::from_f32(value).to_f32(),
        };
        let a = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            extreme,
            -extreme,
        ]
        .into_iter()
        .flat_map(|value| [transform(value), transform(0.0), transform(0.0)])
        .collect();
        let b = [
            1.0, -1.0, 2.0, -2.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        ]
        .map(transform)
        .to_vec();
        GemmData::from_inputs(shape, a, b).unwrap()
    }

    fn special_reference(data: &GemmData, precision: Precision) -> Vec<f32> {
        let shape = data.shape();
        let (a, b) = data.inputs();
        let mut output = vec![0.0_f32; shape.m * shape.n];
        for row in 0..shape.m {
            for column in 0..shape.n {
                let mut sum = 0.0_f32;
                for inner in 0..shape.k {
                    let lhs = a[row * shape.k + inner];
                    let rhs = b[inner * shape.n + column];
                    sum = match precision {
                        Precision::Fp16Fp32Accumulate => sum + f16::from_f32(lhs * rhs).to_f32(),
                        _ => lhs.mul_add(rhs, sum),
                    };
                }
                output[row * shape.n + column] = sum;
            }
        }
        output
    }

    fn run_special_case(precision: Precision) {
        let data = special_data(precision);
        let expected = special_reference(&data, precision);
        let mut backend = MetalGemm::new_with_data(data, precision).unwrap();
        backend.execute().unwrap();
        backend.synchronize().unwrap();
        let len = expected.len();
        // SAFETY: the shared output buffer is live and the command completed.
        let actual = unsafe { slice::from_raw_parts(backend.c.contents().cast::<f32>(), len) };
        validate_special_output(&expected, actual, 2.0e-3, 1.0e-5, false).unwrap();
    }

    #[test]
    fn fp32_special_values_follow_ieee_policy_on_odd_shape() {
        run_special_case(Precision::Fp32);
    }

    #[test]
    fn fp16_special_values_follow_ieee_policy_on_odd_shape() {
        run_special_case(Precision::Fp16Fp32Accumulate);
    }

    #[test]
    fn bf16_conversion_special_values_follow_ieee_policy_on_odd_shape() {
        run_special_case(Precision::Bf16StorageFp32Compute);
    }
}
