use std::{
    ffi::c_void,
    mem::{size_of, size_of_val},
    slice,
};

use half::f16;
use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};

use super::{
    BackendDescriptor, GemmBackend, GemmShape, QuantizationDescriptor, Validation,
    data::SplitMix64,
    metal::{device_elapsed_ms, ensure_completed},
};
use crate::{
    error::{Error, Result},
    format::MxFp4Tensor,
};

const SOURCE: &str = include_str!("../../shaders/gemm_mxfp4.metal");

#[repr(C)]
struct Dimensions {
    m: u32,
    n: u32,
    k: u32,
}

/// Fused software OCP MXFP4 decode-compute kernel. Reported throughput is
/// algorithmic/equivalent GEMM throughput, never native FP4 or NVFP4 TOPS.
pub struct MetalMxFp4 {
    shape: GemmShape,
    activations_host: Vec<f16>,
    decoded_weights_host: Vec<f32>,
    weights_host: MxFp4Tensor,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
    activations: Buffer,
    packed_weights: Buffer,
    scales: Buffer,
    output: Buffer,
    dimensions: Dimensions,
    grid: MTLSize,
    last_device_ms: Option<f64>,
}

impl MetalMxFp4 {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        let dimensions = Dimensions {
            m: to_u32(shape.m)?,
            n: to_u32(shape.n)?,
            k: to_u32(shape.k)?,
        };
        let mut generator = SplitMix64(seed);
        let activations_host = (0..elements(shape.m, shape.k)?)
            .map(|_| f16::from_f32(generator.next_f32()))
            .collect::<Vec<_>>();
        let source_weights = (0..elements(shape.k, shape.n)?)
            .map(|_| generator.next_f32())
            .collect::<Vec<_>>();
        let weights_host = MxFp4Tensor::quantize(&source_weights)
            .map_err(|error| Error::InvalidConfiguration(error.to_string()))?;
        let decoded_weights_host = weights_host.decode();

        let device = Device::system_default()
            .ok_or_else(|| Error::Metal("no system-default Metal device".into()))?;
        let library = device
            .new_library_with_source(SOURCE, &CompileOptions::new())
            .map_err(|error| Error::Metal(format!("MXFP4 shader compilation: {error}")))?;
        let function = library
            .get_function("gemm_mxfp4_fused", None)
            .map_err(|error| Error::Metal(format!("MXFP4 kernel lookup: {error}")))?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|error| Error::Metal(format!("MXFP4 pipeline creation: {error}")))?;
        let activations = buffer_from_slice(&device, &activations_host);
        let packed_weights = buffer_from_slice(&device, weights_host.packed_elements());
        let scales = buffer_from_slice(&device, weights_host.e8m0_scales());
        let output = device.new_buffer(
            byte_len::<f32>(elements(shape.m, shape.n)?)?,
            MTLResourceOptions::StorageModeShared,
        );
        Ok(Self {
            shape,
            activations_host,
            decoded_weights_host,
            weights_host,
            queue: device.new_command_queue(),
            pipeline,
            activations,
            packed_weights,
            scales,
            output,
            dimensions,
            grid: MTLSize {
                width: shape.n as u64,
                height: shape.m as u64,
                depth: 1,
            },
            last_device_ms: None,
        })
    }
}

impl GemmBackend for MetalMxFp4 {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            workload_kind: super::WorkloadKind::DecodeGemm,
            name: "custom-metal-ocp-mxfp4-fused",
            device: "GPU/Metal",
            storage_datatype: "OCP MXFP4 E2M1 packed low-nibble-first, block32 E8M0 scale",
            activation_datatype: "FP16",
            compute_datatype: "software E2M1/E8M0 decode; FP16 activation converted to FP32 multiply",
            accumulator_datatype: "FP32",
            execution_mode: "fused decode-compute (not native FP4/NVFP4)",
            timing_scope: "synchronized wall; device time reported separately",
            algorithmic_operation_semantics: super::DECODE_GEMM_SEMANTICS,
            operation_rate_unit: "equivalent GFLOP/s",
        }
    }

    fn run(&mut self) -> Result<()> {
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.pipeline);
        encoder.set_buffer(0, Some(&self.activations), 0);
        encoder.set_buffer(1, Some(&self.packed_weights), 0);
        encoder.set_buffer(2, Some(&self.scales), 0);
        encoder.set_buffer(3, Some(&self.output), 0);
        encoder.set_bytes(
            4,
            size_of::<Dimensions>() as u64,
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
        self.last_device_ms = device_elapsed_ms(command_buffer);
        Ok(())
    }

    fn device_time_ms(&self) -> Option<f64> {
        self.last_device_ms
    }

    fn quantization(&self) -> Option<QuantizationDescriptor> {
        let config = self.weights_host.config();
        Some(QuantizationDescriptor {
            scheme: config.format_name,
            specification: Some(config.specification),
            element_encoding: Some(config.element_encoding),
            weight_bits: 4,
            activation_bits: 16,
            group_axis: "linear row-major KxN weight storage",
            group_size: Some(config.block_size),
            scale_datatype: config.scale_encoding,
            scale_layout: "[ceil(K*N/32)], one E8M0 scale per consecutive block32",
            zero_point: 0,
            zero_point_policy: "not applicable; signed E2M1",
        })
    }

    fn validate(&self) -> Result<Validation> {
        let output_len = elements(self.shape.m, self.shape.n)?;
        // SAFETY: shared output remains alive and the command buffer completed before validation.
        let output =
            unsafe { slice::from_raw_parts(self.output.contents().cast::<f32>(), output_len) };
        let count = output_len.min(64);
        let stride = output_len.div_ceil(count);
        let mut checked = 0;
        let mut max_abs = 0.0_f64;
        let mut max_rel = 0.0_f64;
        let mut squared = 0.0_f64;
        for index in (0..output_len).step_by(stride).take(count) {
            let row = index / self.shape.n;
            let column = index % self.shape.n;
            let mut expected = 0.0_f32;
            for inner in 0..self.shape.k {
                expected = self.activations_host[row * self.shape.k + inner]
                    .to_f32()
                    .mul_add(
                        self.decoded_weights_host[inner * self.shape.n + column],
                        expected,
                    );
            }
            let absolute = f64::from((output[index] - expected).abs());
            let relative = absolute / f64::from(expected.abs()).max(1.0e-12);
            max_abs = max_abs.max(absolute);
            max_rel = max_rel.max(relative);
            squared += absolute * absolute;
            checked += 1;
        }
        let tolerance = 2.0e-6_f64 * self.shape.k.max(1) as f64;
        if !max_abs.is_finite() || max_abs > tolerance {
            return Err(Error::Validation(format!(
                "MXFP4 fused GEMM mismatch: max absolute error {max_abs:.3e}, tolerance {tolerance:.3e}"
            )));
        }
        Ok(Validation {
            checked_elements: checked,
            max_absolute_error: max_abs,
            max_relative_error: max_rel,
            rmse: (squared / checked as f64).sqrt(),
        })
    }
}

fn buffer_from_slice<T>(device: &Device, values: &[T]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr().cast::<c_void>(),
        size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}
fn elements(rows: usize, columns: usize) -> Result<usize> {
    rows.checked_mul(columns).ok_or(Error::DimensionOverflow)
}
fn byte_len<T>(count: usize) -> Result<u64> {
    count
        .checked_mul(size_of::<T>())
        .and_then(|v| v.try_into().ok())
        .ok_or(Error::DimensionOverflow)
}
fn to_u32(value: usize) -> Result<u32> {
    value
        .try_into()
        .map_err(|_| Error::InvalidConfiguration("Metal dimensions must fit uint32".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_odd_shape_and_partial_block32() {
        let mut backend = MetalMxFp4::new(GemmShape { m: 7, n: 9, k: 35 }, 0x5eed).unwrap();
        backend.run().unwrap();
        assert_eq!(backend.validate().unwrap().checked_elements, 63);
    }
}
