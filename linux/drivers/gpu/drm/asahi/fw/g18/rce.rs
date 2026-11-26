// SPDX-License-Identifier: MIT

//! Register command phases and hardware references.

use super::{put, EncodeError};

pub(crate) const ENTRY_BYTES: usize = 12;
pub(crate) const PHASE_BYTES: usize = 1824;
const PHASE_ADDRESS_OFFSET: usize = 1792;
const PHASE_COUNT_OFFSET: usize = 1800;
pub(crate) const MAX_ENTRIES: usize = PHASE_ADDRESS_OFFSET / ENTRY_BYTES;
const REGISTER_MASK: u32 = 0x3fff8;

pub(crate) const REFERENCES_BYTES: usize = 40;
pub(crate) const MAX_REFERENCES: usize = 4;
pub(crate) const REFERENCE_ALIGNMENT: u64 = 32;
pub(crate) const MAX_REFERENCE_COUNT: u8 = 127;
const REFERENCE_ADDRESS_MASK: u64 = (1 << 38) - 1;

#[derive(Debug, Copy, Clone)]
pub(crate) struct RegisterWrite {
    pub(crate) register: u32,
    pub(crate) value: u64,
    pub(crate) mode: u8,
}

pub(crate) fn encode_phase(
    output: &mut [u8; PHASE_BYTES],
    address: u64,
    writes: &[RegisterWrite],
) -> Result<(), EncodeError> {
    if writes.len() > MAX_ENTRIES {
        return Err(EncodeError::EntryCount);
    }
    for write in writes {
        if write.register & !REGISTER_MASK != 0 {
            return Err(EncodeError::Register);
        }
        if write.mode > 1 {
            return Err(EncodeError::Mode);
        }
    }
    output.fill(0);
    for (index, write) in writes.iter().enumerate() {
        let offset = index * ENTRY_BYTES;
        put(
            output,
            offset,
            (write.register | u32::from(write.mode)).to_le_bytes(),
        );
        put(output, offset + 4, write.value.to_le_bytes());
    }
    put(output, PHASE_ADDRESS_OFFSET, address.to_le_bytes());
    put(
        output,
        PHASE_COUNT_OFFSET,
        (writes.len() as u16).to_le_bytes(),
    );
    Ok(())
}

pub(crate) fn encode_references(
    output: &mut [u8; REFERENCES_BYTES],
    mode: u8,
    references: &[(u64, u8)],
) -> Result<(), EncodeError> {
    if mode > 3 {
        return Err(EncodeError::Mode);
    }
    if references.len() > MAX_REFERENCES {
        return Err(EncodeError::EntryCount);
    }
    for &(address, count) in references {
        if address % REFERENCE_ALIGNMENT != 0 {
            return Err(EncodeError::Alignment);
        }
        if address / REFERENCE_ALIGNMENT > REFERENCE_ADDRESS_MASK {
            return Err(EncodeError::Address);
        }
        if count > MAX_REFERENCE_COUNT {
            return Err(EncodeError::EntryCount);
        }
    }
    output.fill(0);
    put(output, 0, u64::from(mode).to_le_bytes());
    for (index, &(address, count)) in references.iter().enumerate() {
        let entry = (address / REFERENCE_ALIGNMENT) | (u64::from(count) << 43);
        put(output, 8 + index * 8, entry.to_le_bytes());
    }
    Ok(())
}
