use std::{
    ffi::c_void,
    mem::{size_of, size_of_val},
    slice,
};

use metal::{Buffer, CommandQueue, Device, MTLResourceOptions};

use super::metal::{device_elapsed_ms, ensure_completed};
use crate::error::{Error, Result};

/// Synchronized Metal blit copy. Counted traffic is exactly one source read and
/// one destination write per requested byte; it is not a DRAM-counter claim.
pub(crate) struct MetalCopy {
    queue: CommandQueue,
    source: Buffer,
    destination: Buffer,
    bytes: u64,
    expected_first: u64,
    expected_last: u64,
}

impl MetalCopy {
    pub(crate) fn new(elements: usize, seed: u64) -> Result<Self> {
        let values = (0..elements)
            .map(|index| seed.wrapping_add(index as u64).rotate_left(17))
            .collect::<Vec<_>>();
        let bytes =
            u64::try_from(size_of_val(values.as_slice())).map_err(|_| Error::DimensionOverflow)?;
        let device = Device::system_default()
            .ok_or_else(|| Error::Metal("no system-default Metal device".into()))?;
        let source = device.new_buffer_with_data(
            values.as_ptr().cast::<c_void>(),
            bytes,
            MTLResourceOptions::StorageModeShared,
        );
        let destination = device.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
        Ok(Self {
            queue: device.new_command_queue(),
            source,
            destination,
            bytes,
            expected_first: values[0],
            expected_last: values[elements - 1],
        })
    }

    pub(crate) fn execute(&mut self) -> Result<Option<f64>> {
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_blit_command_encoder();
        encoder.copy_from_buffer(&self.source, 0, &self.destination, 0, self.bytes);
        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();
        ensure_completed(command_buffer)?;
        Ok(device_elapsed_ms(command_buffer))
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let elements = self.bytes as usize / size_of::<u64>();
        // SAFETY: destination is a live shared buffer and completed blit writes are visible.
        let values =
            unsafe { slice::from_raw_parts(self.destination.contents().cast::<u64>(), elements) };
        if values.first() != Some(&self.expected_first)
            || values.last() != Some(&self.expected_last)
        {
            return Err(Error::Validation(
                "Metal bandwidth copy destination does not match source sentinels".into(),
            ));
        }
        Ok(())
    }
}
