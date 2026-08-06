use std::{ffi::c_void, mem::size_of, slice};

use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};

use super::metal::{device_elapsed_ms, ensure_completed};
use crate::{
    cli::BandwidthOperation,
    error::{Error, Result},
};

const SOURCE: &str = include_str!("../../shaders/bandwidth.metal");
const READ_THREADS: usize = 256;

/// Synchronized Metal streaming workload. The reported byte count is the
/// explicit algorithmic traffic of the kernel/blit, not a DRAM-counter claim.
pub(crate) struct MetalBandwidth {
    operation: BandwidthOperation,
    queue: CommandQueue,
    source: Buffer,
    destination: Buffer,
    checksum: Option<Buffer>,
    pipeline: Option<ComputePipelineState>,
    elements: usize,
    seed: u64,
    sequence: u64,
}

impl MetalBandwidth {
    pub(crate) fn new(operation: BandwidthOperation, elements: usize, seed: u64) -> Result<Self> {
        let values = source_values(elements, seed);
        let bytes = byte_len(elements)?;
        let device = Device::system_default()
            .ok_or_else(|| Error::Metal("no system-default Metal device".into()))?;
        let source = device.new_buffer_with_data(
            values.as_ptr().cast::<c_void>(),
            bytes,
            MTLResourceOptions::StorageModeShared,
        );
        let destination = device.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
        let (pipeline, checksum) = match operation {
            BandwidthOperation::Copy => (None, None),
            BandwidthOperation::Read | BandwidthOperation::Write => {
                let options = CompileOptions::new();
                let library =
                    device
                        .new_library_with_source(SOURCE, &options)
                        .map_err(|error| {
                            Error::Metal(format!("bandwidth shader compilation: {error}"))
                        })?;
                let name = match operation {
                    BandwidthOperation::Read => "stream_read_u64",
                    BandwidthOperation::Write => "stream_write_u64",
                    BandwidthOperation::Copy => unreachable!(),
                };
                let function = library
                    .get_function(name, None)
                    .map_err(|error| Error::Metal(format!("bandwidth kernel lookup: {error}")))?;
                let pipeline = device
                    .new_compute_pipeline_state_with_function(&function)
                    .map_err(|error| {
                        Error::Metal(format!("bandwidth pipeline creation: {error}"))
                    })?;
                let checksum = (operation == BandwidthOperation::Read).then(|| {
                    device.new_buffer(
                        byte_len(READ_THREADS).expect("fixed checksum buffer fits u64"),
                        MTLResourceOptions::StorageModeShared,
                    )
                });
                (Some(pipeline), checksum)
            }
        };
        Ok(Self {
            operation,
            queue: device.new_command_queue(),
            source,
            destination,
            checksum,
            pipeline,
            elements,
            seed,
            sequence: 0,
        })
    }

    pub(crate) fn execute(&mut self) -> Result<Option<f64>> {
        self.sequence = self.sequence.wrapping_add(1);
        let command_buffer = self.queue.new_command_buffer();
        match self.operation {
            BandwidthOperation::Copy => {
                let encoder = command_buffer.new_blit_command_encoder();
                encoder.copy_from_buffer(
                    &self.source,
                    0,
                    &self.destination,
                    0,
                    byte_len(self.elements)?,
                );
                encoder.end_encoding();
            }
            BandwidthOperation::Read | BandwidthOperation::Write => {
                let encoder = command_buffer.new_compute_command_encoder();
                encoder
                    .set_compute_pipeline_state(self.pipeline.as_ref().expect("compute pipeline"));
                encoder.set_buffer(0, Some(&self.source), 0);
                encoder.set_buffer(1, Some(&self.destination), 0);
                if let Some(checksum) = &self.checksum {
                    encoder.set_buffer(2, Some(checksum), 0);
                }
                let count = u64::try_from(self.elements).map_err(|_| Error::DimensionOverflow)?;
                encoder.set_bytes(3, size_of::<u64>() as u64, (&raw const count).cast());
                encoder.set_bytes(
                    4,
                    size_of::<u64>() as u64,
                    (&raw const self.sequence).cast(),
                );
                encoder.dispatch_threads(
                    MTLSize {
                        width: READ_THREADS as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                );
                encoder.end_encoding();
            }
        }
        command_buffer.commit();
        command_buffer.wait_until_completed();
        ensure_completed(command_buffer)?;
        Ok(device_elapsed_ms(command_buffer))
    }

    pub(crate) fn validate(&self) -> Result<()> {
        match self.operation {
            BandwidthOperation::Copy => self.validate_copy(),
            BandwidthOperation::Read => self.validate_read(),
            BandwidthOperation::Write => self.validate_write(),
        }
    }

    fn validate_copy(&self) -> Result<()> {
        let output = buffer_values(&self.destination, self.elements);
        for index in sentinel_indices(self.elements) {
            if output[index] != source_value(index, self.seed) {
                return Err(Error::Validation(format!(
                    "Metal bandwidth copy sentinel mismatch at element {index}"
                )));
            }
        }
        Ok(())
    }

    fn validate_read(&self) -> Result<()> {
        let actual = buffer_values(self.checksum.as_ref().expect("read checksum"), READ_THREADS);
        let mut expected = vec![0_u64; READ_THREADS];
        for (index, value) in source_values(self.elements, self.seed)
            .into_iter()
            .enumerate()
        {
            expected[index % READ_THREADS] = expected[index % READ_THREADS].wrapping_add(value);
        }
        if actual != expected {
            return Err(Error::Validation(
                "Metal bandwidth read checksum does not match the complete source".into(),
            ));
        }
        Ok(())
    }

    fn validate_write(&self) -> Result<()> {
        let output = buffer_values(&self.destination, self.elements);
        for index in sentinel_indices(self.elements) {
            let expected = write_value(index, self.sequence);
            if output[index] != expected {
                return Err(Error::Validation(format!(
                    "Metal bandwidth write sentinel mismatch at element {index}"
                )));
            }
        }
        Ok(())
    }
}

fn source_values(elements: usize, seed: u64) -> Vec<u64> {
    (0..elements)
        .map(|index| source_value(index, seed))
        .collect()
}

fn source_value(index: usize, seed: u64) -> u64 {
    seed.wrapping_add(index as u64).rotate_left(17)
}

fn write_value(index: usize, sequence: u64) -> u64 {
    sequence ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

fn sentinel_indices(elements: usize) -> [usize; 3] {
    [0, elements / 2, elements - 1]
}

fn buffer_values(buffer: &Buffer, elements: usize) -> &[u64] {
    // SAFETY: the shared buffer remains live, has at least `elements` u64s, and
    // callers invoke this only after the command buffer completed.
    unsafe { slice::from_raw_parts(buffer.contents().cast::<u64>(), elements) }
}

fn byte_len(elements: usize) -> Result<u64> {
    elements
        .checked_mul(size_of::<u64>())
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or(Error::DimensionOverflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_and_write_validate_odd_element_counts() {
        for operation in [BandwidthOperation::Read, BandwidthOperation::Write] {
            let mut workload = MetalBandwidth::new(operation, 259, 0x5eed).unwrap();
            workload.execute().unwrap();
            workload.execute().unwrap();
            workload.validate().unwrap();
        }
    }

    #[test]
    fn blit_copy_still_validates_odd_element_counts() {
        let mut workload = MetalBandwidth::new(BandwidthOperation::Copy, 259, 0x5eed).unwrap();
        workload.execute().unwrap();
        workload.validate().unwrap();
    }
}
