// SPDX-License-Identifier: MIT

//! Firmware work command of a vertex job.
//!
//! Fields named by offset are copied by the platform's driver from a source that is known but
//! whose meaning is not; their documentation names what the captures hold.

use super::{
    put,
    rce::{self, RegisterWrite},
    EncodeError,
};

pub(crate) const WORK_BYTES: usize = 2432;

const TAG_WORK: u32 = 0;
const PHASE: usize = 96;
const TAIL: usize = PHASE + rce::PHASE_BYTES;
const CONTEXTS: u32 = 64;
const FIELD_1960_LIMIT: u64 = 1 << 40;
const REFERENCE_ADDRESS_LIMIT: u64 = 1 << 38;

#[derive(Debug, Copy, Clone)]
pub(crate) struct Stamp {
    pub(crate) address: u64,
    pub(crate) firmware_address: u64,
    pub(crate) value: u32,
    pub(crate) slot: u32,
}

/// Parameter buffer the job writes to. Addresses are firmware addresses.
#[derive(Debug, Copy, Clone)]
pub(crate) struct ParameterBuffer {
    /// Index of the parameter buffer's entry in the hardware table.
    pub(crate) id: u32,
    /// The parameter buffer's 192-byte state.
    pub(crate) state: u64,
    /// The 128-byte record the job's scene uses.
    pub(crate) record: u64,
    /// End of the records.
    pub(crate) records_end: u64,
    /// Zero in every capture.
    pub(crate) field_28: u32,
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct Work<'a> {
    /// GPU address of the work command itself.
    pub(crate) work: u64,
    /// Number of the command in its command queue, from 1 in the captures.
    pub(crate) sequence: u64,
    /// GPU context the job runs in.
    pub(crate) context: u32,
    /// Firmware addresses.
    pub(crate) notifier: u64,
    pub(crate) stamp: Stamp,
    /// The pool's 160-byte state.
    pub(crate) pool: u64,
    /// The first of the two cells the firmware reports the job's host times in.
    pub(crate) time_cell: u64,
    pub(crate) parameter_buffer: ParameterBuffer,
    /// Every write of the register phase, the ones the hardware replays first.
    pub(crate) writes: &'a [RegisterWrite],
    /// Number of leading writes that the hardware replays itself.
    pub(crate) hardware_writes: u16,
    /// Low six bits join the context in the context register. Zero in every capture.
    pub(crate) field_72: u32,
    /// A GPU address and 0x1000 in every capture.
    pub(crate) field_1920: u64,
    pub(crate) field_1928: u64,
    /// The captures hold the fragment queue's id in the low half and the stamp value of the
    /// fragment job in the high half.
    pub(crate) field_1948: u64,
    pub(crate) field_1956: bool,
    /// A 40-bit value; the captures hold the timestamp of the fragment job.
    pub(crate) field_1960: u64,
    /// Written to both +1968 and +1969; 1 in every capture.
    pub(crate) field_1968: u8,
    pub(crate) field_1974: u64,
    pub(crate) field_1982: u64,
    /// The value the last write to register 0x1c880 holds, before its low two bits are cleared.
    pub(crate) field_2006: u64,
    /// Initial value of register 0x1c898, before the final write sets bit 0.
    pub(crate) field_2142: u64,
    pub(crate) field_2154: bool,
    /// The high half of the value that registers 0x1ca10, 0x11200 and 0xa348 hold.
    pub(crate) field_2158: u32,
    pub(crate) field_2162: u32,
    /// All ones in every capture.
    pub(crate) field_2166: u32,
    pub(crate) field_2194: bool,
    pub(crate) field_2202: bool,
    pub(crate) field_2206: bool,
    pub(crate) field_2238: u32,
    pub(crate) field_2242: bool,
    /// The captures hold the job's timestamp in the low half and 0x100 in the high half.
    pub(crate) field_2246: u64,
    /// The captures hold the low half of the value that registers 0x1ca10, 0x11200 and 0xa348
    /// hold.
    pub(crate) field_2254: u64,
    pub(crate) field_2262: u32,
    pub(crate) field_2318: [u64; 2],
    pub(crate) field_2334: u64,
    pub(crate) field_2342: u64,
    pub(crate) field_2358: bool,
    pub(crate) field_2359: u64,
    pub(crate) field_2399: [u64; 4],
    /// Bit 0 says that `field_2399` is in use; bits 2 and 3 hold a device setting.
    pub(crate) field_2431: u8,
}

impl Work<'_> {
    fn phase_address(&self) -> Result<u64, EncodeError> {
        if self.work % rce::REFERENCE_ALIGNMENT != 0 {
            return Err(EncodeError::Alignment);
        }
        let address = self
            .work
            .checked_add(PHASE as u64)
            .ok_or(EncodeError::Address)?;
        if address / rce::REFERENCE_ALIGNMENT >= REFERENCE_ADDRESS_LIMIT {
            return Err(EncodeError::Address);
        }
        Ok(address)
    }

    fn validate(&self) -> Result<u64, EncodeError> {
        if self.context >= CONTEXTS || self.field_1960 >= FIELD_1960_LIMIT {
            return Err(EncodeError::Index);
        }
        if self.writes.len() > rce::MAX_ENTRIES
            || usize::from(self.hardware_writes) > self.writes.len()
            || self.hardware_writes > u16::from(rce::MAX_REFERENCE_COUNT)
        {
            return Err(EncodeError::EntryCount);
        }
        self.phase_address()
    }

    /// GPU address and length of the register phase, for the hardware queue entry.
    pub(crate) fn phase_references(&self) -> Result<[(u64, u8); 1], EncodeError> {
        Ok([(self.validate()?, self.hardware_writes as u8)])
    }

    pub(crate) fn encode_work(&self, output: &mut [u8; WORK_BYTES]) -> Result<(), EncodeError> {
        let phase_address = self.validate()?;
        let phase: &mut [u8; rce::PHASE_BYTES] = (&mut output[PHASE..TAIL])
            .try_into()
            .map_err(|_| EncodeError::Size)?;
        rce::encode_phase(phase, phase_address, self.writes)?;
        output[..PHASE].fill(0);
        output[TAIL..].fill(0);

        let buffer = &self.parameter_buffer;
        let writes = self.writes.len() as u16;
        put(output, 0, TAG_WORK.to_le_bytes());
        put(output, 4, self.sequence.to_le_bytes());
        put(output, 12, self.context.to_le_bytes());
        put(output, 16, self.notifier.to_le_bytes());
        put(output, 24, buffer.id.to_le_bytes());
        put(output, 28, buffer.field_28.to_le_bytes());
        put(output, 32, buffer.state.to_le_bytes());
        put(output, 40, buffer.record.to_le_bytes());
        put(output, 48, buffer.records_end.to_le_bytes());
        put(output, 56, self.hardware_writes.to_le_bytes());
        put(output, 58, writes.to_le_bytes());
        put(output, 60, writes.to_le_bytes());
        put(output, 72, self.field_72.to_le_bytes());

        put(output, 1920, self.field_1920.to_le_bytes());
        put(output, 1928, self.field_1928.to_le_bytes());
        put(output, 1948, self.field_1948.to_le_bytes());
        put(output, 1956, u32::from(self.field_1956).to_le_bytes());
        put(output, 1960, self.field_1960.to_le_bytes());
        output[1968] = self.field_1968;
        output[1969] = self.field_1968;
        put(output, 1974, self.field_1974.to_le_bytes());
        put(output, 1982, self.field_1982.to_le_bytes());
        put(output, 2006, self.field_2006.to_le_bytes());
        put(output, 2142, self.field_2142.to_le_bytes());
        put(output, 2154, u32::from(self.field_2154).to_le_bytes());
        put(output, 2158, self.field_2158.to_le_bytes());
        put(output, 2162, self.field_2162.to_le_bytes());
        put(output, 2166, self.field_2166.to_le_bytes());
        put(output, 2194, u32::from(self.field_2194).to_le_bytes());
        put(output, 2202, u32::from(self.field_2202).to_le_bytes());
        put(output, 2206, u32::from(self.field_2206).to_le_bytes());
        put(output, 2214, self.stamp.address.to_le_bytes());
        put(output, 2222, self.stamp.firmware_address.to_le_bytes());
        put(output, 2230, self.stamp.value.to_le_bytes());
        put(output, 2234, self.stamp.slot.to_le_bytes());
        put(output, 2238, self.field_2238.to_le_bytes());
        put(output, 2242, u32::from(self.field_2242).to_le_bytes());
        put(output, 2246, self.field_2246.to_le_bytes());
        put(output, 2254, self.field_2254.to_le_bytes());
        put(output, 2262, self.field_2262.to_le_bytes());
        put(output, 2302, self.time_cell.to_le_bytes());
        put(output, 2318, self.field_2318[0].to_le_bytes());
        put(output, 2326, self.field_2318[1].to_le_bytes());
        put(output, 2334, self.field_2334.to_le_bytes());
        put(output, 2342, self.field_2342.to_le_bytes());
        put(output, 2350, self.pool.to_le_bytes());
        output[2358] = self.field_2358.into();
        put(output, 2359, self.field_2359.to_le_bytes());
        for (index, word) in self.field_2399.iter().enumerate() {
            put(output, 2399 + index * 8, word.to_le_bytes());
        }
        output[2431] = self.field_2431;
        Ok(())
    }
}
