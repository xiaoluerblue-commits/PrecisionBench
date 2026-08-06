//! Minimal bindings for the public MPSMatrix API.
//!
//! `metal-rs` exposes MPS device detection but not MPSMatrix. Keeping this
//! binding local makes the Objective-C surface small and auditable.

use std::{ffi::c_void, mem::size_of, ptr::NonNull, slice};

use foreign_types::ForeignTypeRef;
use metal::{Buffer, CommandQueue, Device, MTLResourceOptions, mps::mps_supports_device};
use objc::{class, msg_send, runtime::Object, sel, sel_impl};

use super::{
    BackendDescriptor, GemmBackend, GemmShape, Validation, data::GemmData,
    metal::MetalExecutionState,
};
use crate::error::{Error, Result};

#[link(name = "MetalPerformanceShaders", kind = "framework")]
unsafe extern "C" {}

// Public MPSDataTypeFloat32 value from MPSCoreTypes.h.
const MPS_DATA_TYPE_FLOAT32: usize = 0x1000_0020;

struct OwnedObject(NonNull<Object>);

impl OwnedObject {
    fn new(pointer: *mut Object, what: &str) -> Result<Self> {
        NonNull::new(pointer)
            .map(Self)
            .ok_or_else(|| Error::Metal(format!("MPS failed to create {what}")))
    }

    fn as_ptr(&self) -> *mut Object {
        self.0.as_ptr()
    }
}

impl Drop for OwnedObject {
    fn drop(&mut self) {
        unsafe {
            let _: () = msg_send![self.as_ptr(), release];
        }
    }
}

pub struct MpsFp32 {
    data: GemmData,
    queue: CommandQueue,
    multiplication: OwnedObject,
    left_matrix: OwnedObject,
    right_matrix: OwnedObject,
    result_matrix: OwnedObject,
    // MPSMatrix retains its MTLBuffer, but owning these in Rust makes lifetime
    // and result mapping explicit.
    _left_buffer: Buffer,
    _right_buffer: Buffer,
    result_buffer: Buffer,
    result_row_bytes: usize,
    execution: MetalExecutionState,
}

impl MpsFp32 {
    pub fn new(shape: GemmShape, seed: u64) -> Result<Self> {
        let data = GemmData::new(shape, seed)?;
        let device = Device::system_default()
            .ok_or_else(|| Error::Metal("no system-default Metal device".into()))?;
        if !mps_supports_device(&device) {
            return Err(Error::Metal(
                "MPS does not support the selected Metal device".into(),
            ));
        }
        let queue = device.new_command_queue();
        let left_row_bytes = matrix_row_bytes(shape.k)?;
        let right_row_bytes = matrix_row_bytes(shape.n)?;
        let result_row_bytes = matrix_row_bytes(shape.n)?;
        let (a, b) = data.inputs();
        let left_buffer = padded_buffer(&device, a, shape.m, shape.k, left_row_bytes)?;
        let right_buffer = padded_buffer(&device, b, shape.k, shape.n, right_row_bytes)?;
        let result_buffer = empty_buffer(&device, shape.m, result_row_bytes)?;

        let left_descriptor = matrix_descriptor(shape.m, shape.k, left_row_bytes)?;
        let right_descriptor = matrix_descriptor(shape.k, shape.n, right_row_bytes)?;
        let result_descriptor = matrix_descriptor(shape.m, shape.n, result_row_bytes)?;
        let left_matrix = matrix(&left_buffer, &left_descriptor)?;
        let right_matrix = matrix(&right_buffer, &right_descriptor)?;
        let result_matrix = matrix(&result_buffer, &result_descriptor)?;
        let multiplication = multiplication(&device, shape)?;

        Ok(Self {
            data,
            queue,
            multiplication,
            left_matrix,
            right_matrix,
            result_matrix,
            _left_buffer: left_buffer,
            _right_buffer: right_buffer,
            result_buffer,
            result_row_bytes,
            execution: MetalExecutionState::default(),
        })
    }
}

impl GemmBackend for MpsFp32 {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            workload_kind: super::WorkloadKind::DenseGemm,
            name: "mps-matrix-multiplication-fp32",
            device: "GPU/MPS",
            storage_datatype: "FP32",
            activation_datatype: "FP32",
            compute_datatype: "FP32",
            accumulator_datatype: "FP32",
            execution_mode: "system-library",
            timing_scope: "synchronized wall; command-buffer device time reported separately",
            algorithmic_operation_semantics: super::FLOAT_GEMM_SEMANTICS,
            operation_rate_unit: "GFLOP/s",
        }
    }

    fn execute(&mut self) -> Result<()> {
        let command_buffer = self.queue.new_command_buffer();
        unsafe {
            let _: () = msg_send![
                self.multiplication.as_ptr(),
                encodeToCommandBuffer: command_buffer.as_ptr()
                leftMatrix: self.left_matrix.as_ptr()
                rightMatrix: self.right_matrix.as_ptr()
                resultMatrix: self.result_matrix.as_ptr()
            ];
        }
        self.execution.commit(command_buffer)
    }

    fn synchronize(&mut self) -> Result<()> {
        self.execution.synchronize()
    }

    fn device_time_ms(&self) -> Option<f64> {
        self.execution.device_time_ms()
    }

    fn validate(&self) -> Result<Validation> {
        let shape = self.data.shape();
        let stride = self.result_row_bytes / size_of::<f32>();
        let padded_count = shape
            .m
            .checked_mul(stride)
            .ok_or(Error::DimensionOverflow)?;
        let padded = unsafe {
            slice::from_raw_parts(self.result_buffer.contents().cast::<f32>(), padded_count)
        };
        let mut dense = Vec::with_capacity(
            shape
                .m
                .checked_mul(shape.n)
                .ok_or(Error::DimensionOverflow)?,
        );
        for row in padded.chunks_exact(stride) {
            dense.extend_from_slice(&row[..shape.n]);
        }
        self.data.validate_output(&dense)
    }
}

fn matrix_row_bytes(columns: usize) -> Result<usize> {
    let columns: usize = columns;
    let bytes: usize = unsafe {
        msg_send![
            class!(MPSMatrixDescriptor),
            rowBytesFromColumns: columns
            dataType: MPS_DATA_TYPE_FLOAT32
        ]
    };
    if bytes
        < columns
            .checked_mul(size_of::<f32>())
            .ok_or(Error::DimensionOverflow)?
    {
        return Err(Error::Metal(
            "MPS returned an invalid matrix row stride".into(),
        ));
    }
    Ok(bytes)
}

fn matrix_descriptor(rows: usize, columns: usize, row_bytes: usize) -> Result<OwnedObject> {
    let pointer: *mut Object = unsafe {
        msg_send![
            class!(MPSMatrixDescriptor),
            matrixDescriptorWithRows: rows
            columns: columns
            rowBytes: row_bytes
            dataType: MPS_DATA_TYPE_FLOAT32
        ]
    };
    // Convenience constructors return autoreleased objects; retain for the backend lifetime.
    let retained: *mut Object = unsafe { msg_send![pointer, retain] };
    OwnedObject::new(retained, "MPSMatrixDescriptor")
}

fn matrix(buffer: &Buffer, descriptor: &OwnedObject) -> Result<OwnedObject> {
    let allocated: *mut Object = unsafe { msg_send![class!(MPSMatrix), alloc] };
    let pointer: *mut Object = unsafe {
        msg_send![allocated, initWithBuffer: buffer.as_ptr() descriptor: descriptor.as_ptr()]
    };
    OwnedObject::new(pointer, "MPSMatrix")
}

fn multiplication(device: &Device, shape: GemmShape) -> Result<OwnedObject> {
    let allocated: *mut Object = unsafe { msg_send![class!(MPSMatrixMultiplication), alloc] };
    let pointer: *mut Object = unsafe {
        msg_send![
            allocated,
            initWithDevice: device.as_ptr()
            transposeLeft: false
            transposeRight: false
            resultRows: shape.m
            resultColumns: shape.n
            interiorColumns: shape.k
            alpha: 1.0_f64
            beta: 0.0_f64
        ]
    };
    OwnedObject::new(pointer, "MPSMatrixMultiplication")
}

fn padded_buffer(
    device: &Device,
    dense: &[f32],
    rows: usize,
    columns: usize,
    row_bytes: usize,
) -> Result<Buffer> {
    let stride = row_bytes / size_of::<f32>();
    let count = rows.checked_mul(stride).ok_or(Error::DimensionOverflow)?;
    let mut padded = vec![0.0_f32; count];
    for (source, target) in dense
        .chunks_exact(columns)
        .zip(padded.chunks_exact_mut(stride))
    {
        target[..columns].copy_from_slice(source);
    }
    Ok(device.new_buffer_with_data(
        padded.as_ptr().cast::<c_void>(),
        byte_length(rows, row_bytes)?,
        MTLResourceOptions::StorageModeShared,
    ))
}

fn empty_buffer(device: &Device, rows: usize, row_bytes: usize) -> Result<Buffer> {
    Ok(device.new_buffer(
        byte_length(rows, row_bytes)?,
        MTLResourceOptions::StorageModeShared,
    ))
}

fn byte_length(rows: usize, row_bytes: usize) -> Result<u64> {
    rows.checked_mul(row_bytes)
        .and_then(|value| value.try_into().ok())
        .ok_or(Error::DimensionOverflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_odd_non_aligned_shape() {
        let mut backend = MpsFp32::new(GemmShape { m: 7, n: 9, k: 5 }, 0x5eed).unwrap();
        backend.execute().unwrap();
        backend.synchronize().unwrap();
        assert!(backend.validate().unwrap().max_relative_error <= 2.0e-3);
    }
}
