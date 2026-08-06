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
    format::{
        IQ3_XXS_BLOCK_BYTES, IQ3_XXS_ORACLE_BLOCK, IQ3_XXS_QK, IQ3_XXS_UPSTREAM_COMMIT,
        Iq3XxsTensor, iq3_xxs_grid, iq3_xxs_signs,
    },
};

const SOURCE: &str = include_str!("../../shaders/gemm_iq3_xxs.metal");

#[repr(C)]
struct Dimensions {
    m: u32,
    n: u32,
    k: u32,
}

/// Fused pinned GGML IQ3_XXS software decode-compute. Throughput is equivalent
/// logical GEMM throughput, never evidence of native three-bit arithmetic.
pub struct MetalIq3Xxs {
    shape: GemmShape,
    activations_host: Vec<f16>,
    decoded_weights_host: Vec<f32>,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
    activations: Buffer,
    encoded_weights: Buffer,
    grid_table: Buffer,
    sign_table: Buffer,
    output: Buffer,
    dimensions: Dimensions,
    grid: MTLSize,
    last_device_ms: Option<f64>,
}

impl MetalIq3Xxs {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        let logical_weights = elements(shape.k, shape.n)?;
        let block_count = logical_weights.div_ceil(IQ3_XXS_QK);
        let weights = deterministic_weights(block_count, seed)?;
        // CPU-only oracle storage; the GPU receives only encoded blocks/tables.
        let mut decoded_weights_host = vec![0.0; weights.logical_elements()];
        weights
            .decode_into(&mut decoded_weights_host)
            .map_err(|error| Error::Validation(error.to_string()))?;
        let mut generator = SplitMix64(seed ^ 0xe703_7ed1_a0b4_28db);
        let activations_host = (0..elements(shape.m, shape.k)?)
            .map(|_| f16::from_f32(generator.next_f32()))
            .collect::<Vec<_>>();
        let dimensions = Dimensions {
            m: to_u32(shape.m)?,
            n: to_u32(shape.n)?,
            k: to_u32(shape.k)?,
        };
        let device = Device::system_default()
            .ok_or_else(|| Error::Metal("no system-default Metal device".into()))?;
        let library = device
            .new_library_with_source(SOURCE, &CompileOptions::new())
            .map_err(|error| Error::Metal(format!("IQ3_XXS shader compilation: {error}")))?;
        let function = library
            .get_function("gemm_iq3_xxs_fused", None)
            .map_err(|error| Error::Metal(format!("IQ3_XXS kernel lookup: {error}")))?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|error| Error::Metal(format!("IQ3_XXS pipeline creation: {error}")))?;
        let activations = buffer_from_slice(&device, &activations_host);
        let encoded_weights = buffer_from_slice(&device, weights.encoded());
        let grid_table = buffer_from_slice(&device, iq3_xxs_grid());
        let sign_table = buffer_from_slice(&device, iq3_xxs_signs());
        let output = device.new_buffer(
            byte_len::<f32>(elements(shape.m, shape.n)?)?,
            MTLResourceOptions::StorageModeShared,
        );
        Ok(Self {
            shape,
            activations_host,
            decoded_weights_host,
            queue: device.new_command_queue(),
            pipeline,
            activations,
            encoded_weights,
            grid_table,
            sign_table,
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

impl GemmBackend for MetalIq3Xxs {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            workload_kind: super::WorkloadKind::DecodeGemm,
            name: "custom-metal-ggml-iq3-xxs-fused",
            device: "GPU/Metal",
            storage_datatype: "pinned GGML IQ3_XXS, complete 98-byte/256-value blocks (3.0625 encoded bits/value)",
            activation_datatype: "FP16",
            compute_datatype: "software codebook/sign/scale decode; FP16 activation converted to FP32 multiply",
            accumulator_datatype: "FP32",
            execution_mode: "fused decode-compute (not native IQ3/3-bit arithmetic)",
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
        encoder.set_buffer(1, Some(&self.encoded_weights), 0);
        encoder.set_buffer(2, Some(&self.grid_table), 0);
        encoder.set_buffer(3, Some(&self.sign_table), 0);
        encoder.set_buffer(4, Some(&self.output), 0);
        encoder.set_bytes(
            5,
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
            scheme: "GGML IQ3_XXS",
            specification: Some(IQ3_XXS_UPSTREAM_COMMIT),
            element_encoding: Some("256-value/98-byte block_iq3_xxs; little-endian d and qs[96]"),
            weight_bits: 3,
            activation_bits: 16,
            group_axis: "linear row-major KxN storage; final physical block padded outside logical matrix",
            group_size: Some(IQ3_XXS_QK),
            scale_datatype: "FP16 super-block d plus embedded 4-bit group scales",
            scale_layout: "one d per block; one embedded scale per consecutive 32-value group",
            zero_point: 0,
            zero_point_policy: "not applicable; pinned grid and sign codebooks",
        })
    }
    fn validate(&self) -> Result<Validation> {
        let output_len = elements(self.shape.m, self.shape.n)?;
        // SAFETY: shared output is correctly sized and command completion precedes validation.
        let output =
            unsafe { slice::from_raw_parts(self.output.contents().cast::<f32>(), output_len) };
        let count = output_len.min(64);
        let stride = output_len.div_ceil(count);
        let (mut checked, mut max_abs, mut max_rel, mut squared) = (0, 0.0_f64, 0.0_f64, 0.0_f64);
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
        let tolerance = 4.0e-6_f64 * self.shape.k.max(1) as f64;
        if !max_abs.is_finite() || max_abs > tolerance {
            return Err(Error::Validation(format!(
                "IQ3_XXS fused GEMM mismatch: max absolute error {max_abs:.3e}, tolerance {tolerance:.3e}"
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

fn deterministic_weights(blocks: usize, seed: u64) -> Result<Iq3XxsTensor> {
    let capacity = blocks
        .checked_mul(IQ3_XXS_BLOCK_BYTES)
        .ok_or(Error::DimensionOverflow)?;
    let mut encoded = Vec::with_capacity(capacity);
    for block in 0..blocks {
        if block == 0 {
            encoded.extend_from_slice(&IQ3_XXS_ORACLE_BLOCK);
            continue;
        }
        let scale = f16::from_f32(0.125 + ((block + 1) % 17) as f32 / 16.0);
        encoded.extend_from_slice(&scale.to_bits().to_le_bytes());
        let mut state = seed ^ (block as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for _ in 0..96 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            encoded.push(state as u8);
        }
    }
    Iq3XxsTensor::from_bytes(encoded).map_err(|error| Error::Validation(error.to_string()))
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
    fn validates_odd_non_tile_shape_and_partial_final_iq_block() {
        let mut backend = MetalIq3Xxs::new(GemmShape { m: 7, n: 9, k: 35 }, 0x5eed).unwrap();
        assert_eq!(
            deterministic_weights(2, 0x5eed).unwrap().encoded().len(),
            2 * IQ3_XXS_BLOCK_BYTES
        );
        backend.run().unwrap();
        assert_eq!(backend.validate().unwrap().checked_elements, 63);
        assert!(backend.descriptor().execution_mode.contains("not native"));
        assert_eq!(
            backend.quantization().unwrap().specification,
            Some(IQ3_XXS_UPSTREAM_COMMIT)
        );
    }
}
