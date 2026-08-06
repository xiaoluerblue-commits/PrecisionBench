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
        IQ2_XXS_BLOCK_BYTES, IQ2_XXS_ORACLE_BLOCK, IQ2_XXS_QK, IQ2_XXS_UPSTREAM_COMMIT,
        Iq2XxsTensor, iq2_xxs_grid, iq2_xxs_signs,
    },
};

const SOURCE: &str = include_str!("../../shaders/gemm_iq2_xxs.metal");

#[repr(C)]
struct Dimensions {
    m: u32,
    n: u32,
    k: u32,
}

/// Fused pinned GGML IQ2_XXS software decode-compute kernel. Its throughput is
/// equivalent logical GEMM throughput, never evidence of native 2-bit math.
pub struct MetalIq2Xxs {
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

impl MetalIq2Xxs {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        let weight_elements = elements(shape.k, shape.n)?;
        let block_count = weight_elements.div_ceil(IQ2_XXS_QK);
        let weights_host = deterministic_weights(block_count, seed)?;
        let mut decoded_weights_host = vec![0.0; weights_host.logical_elements()];
        weights_host
            .decode_into(&mut decoded_weights_host)
            .map_err(|error| Error::Validation(error.to_string()))?;

        let mut generator = SplitMix64(seed ^ 0xa076_1d64_78bd_642f);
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
            .map_err(|error| Error::Metal(format!("IQ2_XXS shader compilation: {error}")))?;
        let function = library
            .get_function("gemm_iq2_xxs_fused", None)
            .map_err(|error| Error::Metal(format!("IQ2_XXS kernel lookup: {error}")))?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|error| Error::Metal(format!("IQ2_XXS pipeline creation: {error}")))?;
        let activations = buffer_from_slice(&device, &activations_host);
        let encoded_weights = buffer_from_slice(&device, weights_host.encoded());
        let grid_table = buffer_from_slice(&device, iq2_xxs_grid());
        let sign_table = buffer_from_slice(&device, iq2_xxs_signs());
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

impl GemmBackend for MetalIq2Xxs {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            workload_kind: super::WorkloadKind::DecodeGemm,
            name: "custom-metal-ggml-iq2-xxs-fused",
            device: "GPU/Metal",
            storage_datatype: "pinned GGML IQ2_XXS, complete 66-byte/256-value blocks (2.0625 encoded bits/value)",
            activation_datatype: "FP16",
            compute_datatype: "software codebook/sign/scale decode; FP16 activation converted to FP32 multiply",
            accumulator_datatype: "FP32",
            execution_mode: "fused decode-compute (not native IQ2/2-bit arithmetic)",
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
            scheme: "GGML IQ2_XXS",
            specification: Some(IQ2_XXS_UPSTREAM_COMMIT),
            element_encoding: Some("256-value/66-byte block_iq2_xxs; little-endian d and qs[32]"),
            weight_bits: 2,
            activation_bits: 16,
            group_axis: "linear row-major KxN storage; final physical block padded outside logical matrix",
            group_size: Some(IQ2_XXS_QK),
            scale_datatype: "FP16 super-block d plus embedded 4-bit group scales",
            scale_layout: "one d per block; one embedded scale per consecutive 32-value group",
            zero_point: 0,
            zero_point_policy: "not applicable; pinned grid and sign codebooks",
        })
    }

    fn validate(&self) -> Result<Validation> {
        let output_len = elements(self.shape.m, self.shape.n)?;
        // SAFETY: shared output remains alive and command completion precedes validation.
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
        let tolerance = 4.0e-6_f64 * self.shape.k.max(1) as f64;
        if !max_abs.is_finite() || max_abs > tolerance {
            return Err(Error::Validation(format!(
                "IQ2_XXS fused GEMM mismatch: max absolute error {max_abs:.3e}, tolerance {tolerance:.3e}"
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

fn deterministic_weights(blocks: usize, seed: u64) -> Result<Iq2XxsTensor> {
    let capacity = blocks
        .checked_mul(IQ2_XXS_BLOCK_BYTES)
        .ok_or(Error::DimensionOverflow)?;
    let mut encoded = Vec::with_capacity(capacity);
    for block in 0..blocks {
        if block == 0 {
            // The first physical block is the pinned upstream-generated oracle
            // vector, so every Metal validation covers that evidence boundary.
            encoded.extend_from_slice(&IQ2_XXS_ORACLE_BLOCK);
            continue;
        }
        let scale = f16::from_f32(0.125 + ((block + 1) % 17) as f32 / 16.0);
        encoded.extend_from_slice(&scale.to_bits().to_le_bytes());
        let mut state = seed ^ (block as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for _ in 0..32 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            encoded.extend_from_slice(&(state as u16).to_le_bytes());
        }
    }
    Iq2XxsTensor::from_bytes(encoded).map_err(|error| Error::Validation(error.to_string()))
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
    value
        .try_into()
        .map_err(|_| Error::InvalidConfiguration("Metal dimensions must fit uint32".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_odd_non_tile_shape_and_partial_final_iq_block() {
        let mut backend = MetalIq2Xxs::new(GemmShape { m: 7, n: 9, k: 35 }, 0x5eed).unwrap();
        assert_eq!(
            deterministic_weights(2, 0x5eed).unwrap().encoded().len(),
            2 * IQ2_XXS_BLOCK_BYTES
        );
        backend.run().unwrap();
        assert_eq!(backend.validate().unwrap().checked_elements, 63);
        let descriptor = backend.descriptor();
        assert!(descriptor.execution_mode.contains("not native"));
        assert_eq!(descriptor.accumulator_datatype, "FP32");
        let quantization = backend.quantization().unwrap();
        assert_eq!(quantization.scheme, "GGML IQ2_XXS");
        assert_eq!(quantization.specification, Some(IQ2_XXS_UPSTREAM_COMMIT));
    }
}
