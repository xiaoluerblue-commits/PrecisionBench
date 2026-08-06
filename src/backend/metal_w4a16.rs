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
    format::W4A16Weights,
};

const SOURCE: &str = include_str!("../../shaders/gemm_w4a16.metal");

#[repr(C)]
struct Dimensions {
    m: u32,
    n: u32,
    k: u32,
    group_size: u32,
    groups: u32,
}

/// Software decode-compute W4A16 Metal kernel. This is algorithmic/equivalent
/// throughput, not evidence of native INT4 arithmetic.
pub struct MetalW4A16 {
    shape: GemmShape,
    activations_host: Vec<f16>,
    weights_host: W4A16Weights,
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

impl MetalW4A16 {
    pub fn new(shape: GemmShape, seed: u64, group_size: usize) -> Result<Self> {
        let dimensions = Dimensions {
            m: to_u32(shape.m)?,
            n: to_u32(shape.n)?,
            k: to_u32(shape.k)?,
            group_size: to_u32(group_size)?,
            groups: to_u32(shape.k.div_ceil(group_size))?,
        };
        let mut generator = SplitMix64(seed);
        let activations_host = (0..elements(shape.m, shape.k)?)
            .map(|_| f16::from_f32(generator.next_f32()))
            .collect::<Vec<_>>();
        let weights = (0..elements(shape.k, shape.n)?)
            .map(|_| generator.next_f32())
            .collect::<Vec<_>>();
        let weights_host = W4A16Weights::quantize(&weights, shape.k, shape.n, group_size)
            .map_err(|error| Error::InvalidConfiguration(error.to_string()))?;

        let device = Device::system_default()
            .ok_or_else(|| Error::Metal("no system-default Metal device".into()))?;
        let library = device
            .new_library_with_source(SOURCE, &CompileOptions::new())
            .map_err(|error| Error::Metal(format!("W4A16 shader compilation: {error}")))?;
        let function = library
            .get_function("gemm_w4a16_fused", None)
            .map_err(|error| Error::Metal(format!("W4A16 kernel lookup: {error}")))?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|error| Error::Metal(format!("W4A16 pipeline creation: {error}")))?;
        let activations = buffer_from_slice(&device, &activations_host);
        let packed_weights = buffer_from_slice(&device, weights_host.packed());
        let scales = buffer_from_slice(&device, weights_host.scales());
        let output = device.new_buffer(
            byte_len::<f32>(elements(shape.m, shape.n)?)?,
            MTLResourceOptions::StorageModeShared,
        );
        Ok(Self {
            shape,
            activations_host,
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

impl GemmBackend for MetalW4A16 {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            workload_kind: super::WorkloadKind::DecodeGemm,
            name: "custom-metal-w4a16-fused",
            device: "GPU/Metal",
            storage_datatype: "packed signed INT4, per-column K-group FP32 scale",
            activation_datatype: "FP16",
            compute_datatype: "software INT4 decode to FP32 multiply with FP16 activation",
            accumulator_datatype: "FP32",
            execution_mode: "fused decode-compute (not native INT4)",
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
        Some(QuantizationDescriptor {
            scheme: "W4A16 group-wise signed symmetric",
            specification: Some("PrecisionBench signed-symmetric group-wise INT4"),
            element_encoding: Some("signed two's-complement nibble, low nibble first"),
            weight_bits: 4,
            activation_bits: 16,
            group_axis: "K, independently per output column",
            group_size: Some(self.weights_host.config().group_size),
            scale_datatype: "FP32",
            scale_layout: "[column][ceil(K/group_size)]",
            zero_point: 0,
            zero_point_policy: "signed-symmetric",
        })
    }

    fn validate(&self) -> Result<Validation> {
        let output_len = elements(self.shape.m, self.shape.n)?;
        // SAFETY: shared output is alive, correctly sized, and the command completed.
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
                        self.weights_host
                            .dequantized_at(inner, column)
                            .expect("in bounds"),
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
                "W4A16 fused GEMM mismatch: max absolute error {max_abs:.3e}, tolerance {tolerance:.3e}"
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
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or(Error::DimensionOverflow)
}

fn to_u32(value: usize) -> Result<u32> {
    value.try_into().map_err(|_| {
        Error::InvalidConfiguration("Metal dimensions and group-size must fit uint32".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_odd_shape_and_partial_group() {
        let mut backend = MetalW4A16::new(GemmShape { m: 7, n: 9, k: 35 }, 0x5eed, 16).unwrap();
        backend.run().unwrap();
        assert_eq!(backend.validate().unwrap().checked_elements, 63);
    }
}
