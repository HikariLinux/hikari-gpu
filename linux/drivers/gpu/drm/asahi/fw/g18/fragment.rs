// SPDX-License-Identifier: MIT

//! Firmware work command of a fragment job.
//!
//! Fields named by offset are copied by the platform's driver from a source that is known but
//! whose meaning is not; their documentation names what the captures hold.

use super::{
    put,
    rce::{self, RegisterWrite},
    EncodeError,
};

pub(crate) const WORK_BYTES: usize = 8768;
pub(crate) const PHASES: usize = 4;

const TAG_WORK: u32 = 1;
const PHASE: usize = 160;
const TAIL: usize = PHASE + PHASES * rce::PHASE_BYTES;
const CONTEXTS: u32 = 64;
const REFERENCE_ADDRESS_LIMIT: u64 = 1 << 38;
const REGISTER_MASK: u32 = 0x3fff8;

#[derive(Debug, Copy, Clone)]
pub(crate) struct Stamp {
    pub(crate) address: u64,
    pub(crate) firmware_address: u64,
    pub(crate) value: u32,
    pub(crate) slot: u32,
}

/// Parameter buffer the job reads. Addresses are firmware addresses.
#[derive(Debug, Copy, Clone)]
pub(crate) struct ParameterBuffer {
    /// The parameter buffer's 192-byte state.
    pub(crate) state: u64,
    /// The 128-byte record the job's scene uses.
    pub(crate) record: u64,
    /// End of the records.
    pub(crate) records_end: u64,
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct Work<'a> {
    /// GPU address of the work command itself.
    pub(crate) work: u64,
    /// Number of the command in its command queue, from 0 in the captures.
    pub(crate) sequence: u64,
    /// GPU context the job runs in.
    pub(crate) context: u32,
    /// Firmware addresses.
    pub(crate) notifier: u64,
    pub(crate) stamp: Stamp,
    /// The pool's 160-byte state.
    pub(crate) pool: u64,
    /// The two cells the firmware reports the job's host times in.
    pub(crate) time_cells: [u64; 2],
    pub(crate) parameter_buffer: ParameterBuffer,
    /// Every write of each register phase.
    pub(crate) phases: [&'a [RegisterWrite]; PHASES],
    /// Number of leading writes of the first phase that the hardware replays itself.
    pub(crate) hardware_writes: u16,
    /// Number of leading writes of the first phase that end with the second write to register
    /// 0x16020. Written to both +130 and +132.
    pub(crate) field_130: u16,
    /// A GPU address, 0x88, 1 and 0x40004 in every capture.
    pub(crate) field_64: u64,
    pub(crate) field_72: u64,
    pub(crate) field_80: u32,
    pub(crate) field_84: u32,
    pub(crate) field_88: u32,
    pub(crate) field_96: [u64; 2],
    pub(crate) field_112: u64,
    pub(crate) field_120: u32,
    /// Result of a call on the channel; 1 in every capture.
    pub(crate) field_144: u8,
    /// GPU addresses in every capture.
    pub(crate) field_7456: u64,
    pub(crate) field_7472: u64,
    pub(crate) field_7488: u64,
    pub(crate) field_7504: u64,
    /// Sixty-four words copied from the job's descriptor. The captures hold values that the
    /// register phases also hold.
    pub(crate) field_7512: [u64; 64],
    /// The value the first phase writes to register 0x10038.
    pub(crate) field_8024: u64,
    pub(crate) field_8040: u64,
    pub(crate) field_8048: u32,
    pub(crate) field_8052: [u64; 2],
    pub(crate) field_8072: u64,
    pub(crate) field_8080: u32,
    pub(crate) field_8084: [u64; 2],
    pub(crate) field_8104: u64,
    pub(crate) field_8112: u32,
    pub(crate) field_8128: u64,
    pub(crate) field_8136: u32,
    pub(crate) field_8144: u64,
    pub(crate) field_8444: bool,
    pub(crate) field_8448: bool,
    pub(crate) field_8452: bool,
    /// The high half of the value that registers 0x160e0, 0x111f8 and 0xa340 hold.
    pub(crate) field_8456: u32,
    pub(crate) field_8460: u32,
    /// All ones in every capture.
    pub(crate) field_8464: u32,
    pub(crate) field_8484: [bool; 4],
    pub(crate) field_8504: bool,
    pub(crate) field_8536: u32,
    pub(crate) field_8540: u32,
    /// The captures hold the job's timestamp in the low half and 0x100 in the high half.
    pub(crate) field_8544: u64,
    /// The captures hold the low half of the value that registers 0x160e0, 0x111f8 and 0xa340
    /// hold.
    pub(crate) field_8552: u64,
    pub(crate) field_8560: u32,
    pub(crate) field_8564: bool,
    pub(crate) field_8568: [u64; 2],
    pub(crate) field_8584: u64,
    pub(crate) field_8616: [u64; 2],
    pub(crate) field_8632: u64,
    pub(crate) field_8640: u64,
    pub(crate) field_8656: bool,
    pub(crate) field_8657: u64,
    pub(crate) field_8697: u32,
    pub(crate) field_8701: u8,
    pub(crate) field_8702: [u64; 4],
    /// Bit 0 says that `field_8702` is in use; bits 2 and 3 hold a device setting.
    pub(crate) field_8734: u8,
}

fn phase_offset(index: usize) -> usize {
    PHASE + index * rce::PHASE_BYTES
}

impl Work<'_> {
    fn phase_address(&self, index: usize) -> Result<u64, EncodeError> {
        let address = self
            .work
            .checked_add(phase_offset(index) as u64)
            .ok_or(EncodeError::Address)?;
        if address / rce::REFERENCE_ALIGNMENT >= REFERENCE_ADDRESS_LIMIT {
            return Err(EncodeError::Address);
        }
        Ok(address)
    }

    fn validate(&self) -> Result<[u64; PHASES], EncodeError> {
        if self.context >= CONTEXTS {
            return Err(EncodeError::Index);
        }
        let first = self.phases[0].len();
        if self.hardware_writes > self.field_130 || usize::from(self.field_130) > first {
            return Err(EncodeError::EntryCount);
        }
        for (index, writes) in self.phases.iter().enumerate() {
            let replayed = if index == 0 {
                usize::from(self.hardware_writes)
            } else {
                writes.len()
            };
            if writes.len() > rce::MAX_ENTRIES || replayed > usize::from(rce::MAX_REFERENCE_COUNT) {
                return Err(EncodeError::EntryCount);
            }
            for write in writes.iter() {
                if write.register & !REGISTER_MASK != 0 {
                    return Err(EncodeError::Register);
                }
                if write.mode > 1 {
                    return Err(EncodeError::Mode);
                }
            }
        }
        if self.work % rce::REFERENCE_ALIGNMENT != 0 {
            return Err(EncodeError::Alignment);
        }
        let mut addresses = [0; PHASES];
        for (index, address) in addresses.iter_mut().enumerate() {
            *address = self.phase_address(index)?;
        }
        Ok(addresses)
    }

    /// GPU address and length of each register phase, for the hardware queue entry.
    pub(crate) fn phase_references(&self) -> Result<[(u64, u8); PHASES], EncodeError> {
        let addresses = self.validate()?;
        let mut references = [(0, 0); PHASES];
        for (index, reference) in references.iter_mut().enumerate() {
            let count = if index == 0 {
                usize::from(self.hardware_writes)
            } else {
                self.phases[index].len()
            };
            *reference = (addresses[index], count as u8);
        }
        Ok(references)
    }

    pub(crate) fn encode_work(&self, output: &mut [u8; WORK_BYTES]) -> Result<(), EncodeError> {
        let addresses = self.validate()?;
        for (index, writes) in self.phases.iter().enumerate() {
            let offset = phase_offset(index);
            let phase: &mut [u8; rce::PHASE_BYTES] = (&mut output
                [offset..offset + rce::PHASE_BYTES])
                .try_into()
                .map_err(|_| EncodeError::Size)?;
            rce::encode_phase(phase, addresses[index], writes)?;
        }
        output[..PHASE].fill(0);
        output[TAIL..].fill(0);

        let buffer = &self.parameter_buffer;
        put(output, 0, TAG_WORK.to_le_bytes());
        put(output, 4, self.sequence.to_le_bytes());
        put(output, 12, self.context.to_le_bytes());
        put(output, 32, self.notifier.to_le_bytes());
        put(output, 40, buffer.state.to_le_bytes());
        put(output, 48, buffer.record.to_le_bytes());
        put(output, 56, buffer.records_end.to_le_bytes());
        put(output, 64, self.field_64.to_le_bytes());
        put(output, 72, self.field_72.to_le_bytes());
        put(output, 80, self.field_80.to_le_bytes());
        put(output, 84, self.field_84.to_le_bytes());
        put(output, 88, self.field_88.to_le_bytes());
        put(output, 96, self.field_96[0].to_le_bytes());
        put(output, 104, self.field_96[1].to_le_bytes());
        put(output, 112, self.field_112.to_le_bytes());
        put(output, 120, self.field_120.to_le_bytes());
        put(output, 128, self.hardware_writes.to_le_bytes());
        put(output, 130, self.field_130.to_le_bytes());
        put(output, 132, self.field_130.to_le_bytes());
        put(output, 136, (self.phases[0].len() as u16).to_le_bytes());
        output[144] = self.field_144;

        put(output, 7456, self.field_7456.to_le_bytes());
        put(output, 7472, self.field_7472.to_le_bytes());
        put(output, 7488, self.field_7488.to_le_bytes());
        put(output, 7504, self.field_7504.to_le_bytes());
        for (index, word) in self.field_7512.iter().enumerate() {
            put(output, 7512 + index * 8, word.to_le_bytes());
        }
        put(output, 8024, self.field_8024.to_le_bytes());
        put(output, 8040, self.field_8040.to_le_bytes());
        put(output, 8048, self.field_8048.to_le_bytes());
        put(output, 8052, self.field_8052[0].to_le_bytes());
        put(output, 8060, self.field_8052[1].to_le_bytes());
        put(output, 8072, self.field_8072.to_le_bytes());
        put(output, 8080, self.field_8080.to_le_bytes());
        put(output, 8084, self.field_8084[0].to_le_bytes());
        put(output, 8092, self.field_8084[1].to_le_bytes());
        put(output, 8104, self.field_8104.to_le_bytes());
        put(output, 8112, self.field_8112.to_le_bytes());
        put(output, 8128, self.field_8128.to_le_bytes());
        put(output, 8136, self.field_8136.to_le_bytes());
        put(output, 8144, self.field_8144.to_le_bytes());
        put(output, 8444, u32::from(self.field_8444).to_le_bytes());
        put(output, 8448, u32::from(self.field_8448).to_le_bytes());
        put(output, 8452, u32::from(self.field_8452).to_le_bytes());
        put(output, 8456, self.field_8456.to_le_bytes());
        put(output, 8460, self.field_8460.to_le_bytes());
        put(output, 8464, self.field_8464.to_le_bytes());
        for (index, flag) in self.field_8484.iter().enumerate() {
            put(output, 8484 + index * 4, u32::from(*flag).to_le_bytes());
        }
        put(output, 8504, u32::from(self.field_8504).to_le_bytes());
        put(output, 8512, self.stamp.address.to_le_bytes());
        put(output, 8520, self.stamp.firmware_address.to_le_bytes());
        put(output, 8528, self.stamp.value.to_le_bytes());
        put(output, 8532, self.stamp.slot.to_le_bytes());
        put(output, 8536, self.field_8536.to_le_bytes());
        put(output, 8540, self.field_8540.to_le_bytes());
        put(output, 8544, self.field_8544.to_le_bytes());
        put(output, 8552, self.field_8552.to_le_bytes());
        put(output, 8560, self.field_8560.to_le_bytes());
        put(output, 8564, u32::from(self.field_8564).to_le_bytes());
        put(output, 8568, self.field_8568[0].to_le_bytes());
        put(output, 8576, self.field_8568[1].to_le_bytes());
        put(output, 8584, self.field_8584.to_le_bytes());
        put(output, 8600, self.time_cells[0].to_le_bytes());
        put(output, 8608, self.time_cells[1].to_le_bytes());
        put(output, 8616, self.field_8616[0].to_le_bytes());
        put(output, 8624, self.field_8616[1].to_le_bytes());
        put(output, 8632, self.field_8632.to_le_bytes());
        put(output, 8640, self.field_8640.to_le_bytes());
        put(output, 8648, self.pool.to_le_bytes());
        output[8656] = self.field_8656.into();
        put(output, 8657, self.field_8657.to_le_bytes());
        put(output, 8697, self.field_8697.to_le_bytes());
        output[8701] = self.field_8701;
        for (index, word) in self.field_8702.iter().enumerate() {
            put(output, 8702 + index * 8, word.to_le_bytes());
        }
        output[8734] = self.field_8734;
        Ok(())
    }
}
