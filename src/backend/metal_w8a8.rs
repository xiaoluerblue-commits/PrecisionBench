use std::{ffi::c_void, mem::size_of, slice};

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
    format::gemm_w8a8_i32,
};

const SOURCE: &str = include_str!("../../shaders/gemm_w8a8.metal");
const MAX_I8_PRODUCT: usize = 128 * 128;

#[repr(C)]
struct Dimensions {
    m: u32,
    n: u32,
    k: u32,
}

/// Signed W8A8 GEMM with exact INT32 output in a proven non-overflow domain.
pub struct MetalW8A8I32 {
    shape: GemmShape,
    a_host: Vec<i8>,
    b_host: Vec<i8>,
    expected: Vec<i32>,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
    a: Buffer,
    b: Buffer,
    output: Buffer,
    dimensions: Dimensions,
    grid: MTLSize,
    last_device_ms: Option<f64>,
}

impl MetalW8A8I32 {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        ensure_accumulator_domain(shape.k)?;
        let dimensions = Dimensions {
            m: to_u32(shape.m)?,
            n: to_u32(shape.n)?,
            k: to_u32(shape.k)?,
        };
        let mut generator = SplitMix64(seed);
        let a_host = generate_i8_with_boundaries(&mut generator, elements(shape.m, shape.k)?);
        let b_host = generate_i8_with_boundaries(&mut generator, elements(shape.k, shape.n)?);
        let expected = gemm_w8a8_i32(&a_host, &b_host, shape.m, shape.n, shape.k)
            .map_err(|error| Error::Validation(error.to_string()))?;

        let device = Device::system_default()
            .ok_or_else(|| Error::Metal("no system-default Metal device".into()))?;
        let library = device
            .new_library_with_source(SOURCE, &CompileOptions::new())
            .map_err(|error| Error::Metal(format!("W8A8 shader compilation: {error}")))?;
        let function = library
            .get_function("gemm_w8a8_i32", None)
            .map_err(|error| Error::Metal(format!("W8A8 kernel lookup: {error}")))?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|error| Error::Metal(format!("W8A8 pipeline creation: {error}")))?;
        let a = buffer_from_slice(&device, &a_host);
        let b = buffer_from_slice(&device, &b_host);
        let output = device.new_buffer(
            byte_len::<i32>(elements(shape.m, shape.n)?)?,
            MTLResourceOptions::StorageModeShared,
        );
        Ok(Self {
            shape,
            a_host,
            b_host,
            expected,
            queue: device.new_command_queue(),
            pipeline,
            a,
            b,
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

impl GemmBackend for MetalW8A8I32 {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            workload_kind: super::WorkloadKind::DenseGemm,
            name: "custom-metal-w8a8-i32",
            device: "GPU/Metal",
            storage_datatype: "signed INT8 A and B",
            activation_datatype: "signed INT8",
            compute_datatype: "scalar INT8 integer multiply",
            accumulator_datatype: "INT32",
            execution_mode: "custom integer kernel (instruction selection unspecified)",
            timing_scope: "synchronized wall; device time reported separately",
            algorithmic_operation_semantics: super::INTEGER_GEMM_SEMANTICS,
            operation_rate_unit: "G integer op/s",
        }
    }

    fn run(&mut self) -> Result<()> {
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.pipeline);
        encoder.set_buffer(0, Some(&self.a), 0);
        encoder.set_buffer(1, Some(&self.b), 0);
        encoder.set_buffer(2, Some(&self.output), 0);
        encoder.set_bytes(
            3,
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
            scheme: "W8A8 signed symmetric integer",
            specification: Some("PrecisionBench exact signed W8A8 reference"),
            element_encoding: Some("signed two's-complement INT8"),
            weight_bits: 8,
            activation_bits: 8,
            group_axis: "none",
            group_size: None,
            scale_datatype: "none",
            scale_layout: "none",
            zero_point: 0,
            zero_point_policy: "signed-symmetric",
        })
    }

    fn validate(&self) -> Result<Validation> {
        // Keep inputs owned and visible as part of the validation contract.
        debug_assert_eq!(self.a_host.len(), self.shape.m * self.shape.k);
        debug_assert_eq!(self.b_host.len(), self.shape.k * self.shape.n);
        let len = self.expected.len();
        // SAFETY: shared output is alive, sized for len i32 values, and run synchronized.
        let actual = unsafe { slice::from_raw_parts(self.output.contents().cast::<i32>(), len) };
        let count = len.min(64);
        if count == 0 {
            return Err(Error::Validation("W8A8 output matrix is empty".into()));
        }
        let stride = len.div_ceil(count);
        let mut checked = 0;
        for index in (0..len).step_by(stride).take(count) {
            if actual[index] != self.expected[index] {
                return Err(Error::Validation(format!(
                    "W8A8 exact mismatch at output index {index}: device={}, reference={}",
                    actual[index], self.expected[index]
                )));
            }
            checked += 1;
        }
        Ok(Validation {
            checked_elements: checked,
            max_absolute_error: 0.0,
            max_relative_error: 0.0,
            rmse: 0.0,
        })
    }
}

fn generate_i8_with_boundaries(generator: &mut SplitMix64, len: usize) -> Vec<i8> {
    let mut values = (0..len)
        .map(|_| (generator.next_f32() * 256.0) as i8)
        .collect::<Vec<_>>();
    for (slot, boundary) in values.iter_mut().zip([i8::MIN, i8::MAX, 0]) {
        *slot = boundary;
    }
    values
}

fn ensure_accumulator_domain(k: usize) -> Result<()> {
    if k > i32::MAX as usize / MAX_I8_PRODUCT {
        return Err(Error::InvalidConfiguration(format!(
            "W8A8 K={k} cannot guarantee INT32 accumulation without overflow"
        )));
    }
    Ok(())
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

fn buffer_from_slice<T>(device: &Device, values: &[T]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr().cast::<c_void>(),
        std::mem::size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn to_u32(value: usize) -> Result<u32> {
    value
        .try_into()
        .map_err(|_| Error::InvalidConfiguration("Metal W8A8 dimensions must fit uint32".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_odd_non_tile_aligned_shape_exactly() {
        let mut backend = MetalW8A8I32::new(GemmShape { m: 7, n: 9, k: 5 }, 0x5eed).unwrap();
        backend.run().unwrap();
        let validation = backend.validate().unwrap();
        assert_eq!(validation.checked_elements, 63);
        assert_eq!(validation.max_absolute_error, 0.0);
    }

    #[test]
    fn rejects_domain_that_may_overflow_i32() {
        assert!(ensure_accumulator_domain(i32::MAX as usize / MAX_I8_PRODUCT + 1).is_err());
    }
}
