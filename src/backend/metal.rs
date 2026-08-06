use std::{
    ffi::c_void,
    mem::{size_of, size_of_val},
    slice,
};

use foreign_types::ForeignTypeRef;
use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};

use super::{BackendDescriptor, GemmBackend, GemmShape, Validation, data::GemmData};
use crate::error::{Error, Result};

const SOURCE: &str = include_str!("../../shaders/gemm_fp32.metal");

#[link(name = "objc")]
unsafe extern "C" {
    fn sel_registerName(name: *const i8) -> *const c_void;
    fn objc_msgSend();
}

#[repr(C)]
struct GemmDimensions {
    m: u32,
    n: u32,
    k: u32,
}

/// A deliberately simple, auditable Metal FP32 baseline. It is not MPS and is
/// not intended to represent the fastest matrix implementation on the device.
pub struct MetalFp32 {
    data: GemmData,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
    a: Buffer,
    b: Buffer,
    c: Buffer,
    dimensions: GemmDimensions,
    grid: MTLSize,
    last_device_ms: Option<f64>,
}

impl MetalFp32 {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        let dimensions = GemmDimensions {
            m: shape.m.try_into().map_err(|_| dimension_error())?,
            n: shape.n.try_into().map_err(|_| dimension_error())?,
            k: shape.k.try_into().map_err(|_| dimension_error())?,
        };
        let data = GemmData::new(shape, seed)?;
        let device = Device::system_default()
            .ok_or_else(|| Error::Metal("no system-default Metal device".into()))?;
        let options = CompileOptions::new();
        let library = device
            .new_library_with_source(SOURCE, &options)
            .map_err(|error| Error::Metal(format!("shader compilation: {error}")))?;
        let function = library
            .get_function("gemm_fp32", None)
            .map_err(|error| Error::Metal(format!("kernel lookup: {error}")))?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|error| Error::Metal(format!("pipeline creation: {error}")))?;
        let queue = device.new_command_queue();
        let (a_data, b_data) = data.inputs();
        let a = buffer_from_slice(&device, a_data);
        let b = buffer_from_slice(&device, b_data);
        let c_bytes = byte_len(
            shape
                .m
                .checked_mul(shape.n)
                .ok_or(Error::DimensionOverflow)?,
        )?;
        let c = device.new_buffer(c_bytes, MTLResourceOptions::StorageModeShared);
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
            last_device_ms: None,
        })
    }
}

impl GemmBackend for MetalFp32 {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            name: "custom-metal-fp32",
            device: "GPU/Metal",
            storage_datatype: "FP32",
            compute_datatype: "FP32",
            accumulator_datatype: "FP32",
            execution_mode: "custom-kernel",
            timing_scope: "synchronized wall; device time reported separately",
        }
    }

    fn run(&mut self) {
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
        command_buffer.commit();
        command_buffer.wait_until_completed();
        let start = command_buffer_timestamp(command_buffer, c"GPUStartTime");
        let end = command_buffer_timestamp(command_buffer, c"GPUEndTime");
        self.last_device_ms = (start.is_finite() && end.is_finite() && end >= start && start > 0.0)
            .then_some((end - start) * 1_000.0);
    }

    fn device_time_ms(&self) -> Option<f64> {
        self.last_device_ms
    }

    fn validate(&self) -> Result<Validation> {
        // Validation is called after all samples, and the shared buffer is synchronized.
        let count = self.data.output().len();
        // SAFETY: c remains alive and contains count f32 elements after wait_until_completed.
        let output = unsafe { slice::from_raw_parts(self.c.contents().cast::<f32>(), count) };
        self.data.validate_output(output)
    }
}

pub(super) fn command_buffer_timestamp(
    buffer: &metal::CommandBufferRef,
    selector: &std::ffi::CStr,
) -> f64 {
    type TimestampMessage = unsafe extern "C" fn(*mut c_void, *const c_void) -> f64;
    // metal-rs 0.33 does not expose these readonly MTLCommandBuffer properties. The
    // Objective-C message ABI for a receiver, selector and f64 return is stable here.
    // The command buffer has completed and both selectors are public Metal API.
    unsafe {
        let selector = sel_registerName(selector.as_ptr());
        let message: TimestampMessage = std::mem::transmute(objc_msgSend as *const ());
        message(buffer.as_ptr().cast::<c_void>(), selector)
    }
}

fn buffer_from_slice(device: &Device, values: &[f32]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr().cast::<c_void>(),
        size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn byte_len(elements: usize) -> Result<u64> {
    elements
        .checked_mul(size_of::<f32>())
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
    fn validates_odd_non_tile_aligned_shape() {
        let mut backend = MetalFp32::new(GemmShape { m: 7, n: 9, k: 5 }, 0x5eed).unwrap();
        backend.run();
        let validation = backend.validate().unwrap();
        assert_eq!(validation.checked_elements, 63);
        assert!(validation.max_relative_error <= 2.0e-3);
    }
}
