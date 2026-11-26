// SPDX-License-Identifier: MIT

//! The memory pool a shader core takes its private memory from.
//!
//! Field meanings are known only as far as they are named here. The remaining values are the
//! ones the platform's driver was observed to use for a pool of this shape.

use super::{put, EncodeError};

pub(crate) const POOL_BYTES: usize = 160;
pub(crate) const TABLE_BYTES: usize = 0x8000;
pub(crate) const HARDWARE_ENTRY_WORDS: usize = 16;
pub(crate) const HARDWARE_ENTRY_BYTES: usize = HARDWARE_ENTRY_WORDS * 8;
const TABLE_GLOBAL_0: u64 = 0x0000_0000_003f_003f;
/// Bytes of one ring slot.
pub(crate) const RING_SLOT_BYTES: u64 = 0x158000;
pub(crate) const RING_SLOTS: u64 = 12;
/// Bytes between the start of the ring allocation and its first slot.
pub(crate) const RING_SLOT_OFFSET: u64 = 0x4000 - 1024;
pub(crate) const BLOCK_BYTES: u64 = 0x200000;
pub(crate) const BLOCKS: usize = 3;
const BLOCK_ADDRESS_SHIFT: u32 = 20;
/// Event bank that reports this pool's events.
pub(crate) const EVENT_BANK: u32 = 2;

const SEED: u64 = 1;
const OBSERVED_0C: u32 = 2;
const OBSERVED_44: u64 = 0x9a;
const OBSERVED_98: u32 = 1;
const OBSERVED_9C: u8 = 2;

#[derive(Debug, Copy, Clone)]
pub(crate) struct Pool {
    /// Index of the pool's entry in the hardware table.
    pub(crate) slot: u32,
    /// GPU address of the first ring slot.
    pub(crate) ring: u64,
    /// GPU address of the table of block addresses.
    pub(crate) block_table: u64,
    /// Firmware address of the word that counts pool growth.
    pub(crate) growth: u64,
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct Parameters {
    pub(crate) sequence: u64,
    pub(crate) field_0c: u32,
    pub(crate) field_10: u32,
    pub(crate) ring_slot_bytes: u64,
    pub(crate) field_44: u64,
    pub(crate) block_count: u32,
    pub(crate) block_bytes: u64,
    pub(crate) field_7c: u32,
    pub(crate) growth_count: u64,
    pub(crate) field_98: u32,
    pub(crate) field_9c: u8,
}

pub(crate) const COMPUTE_PARAMETERS: Parameters = Parameters {
    sequence: SEED,
    field_0c: OBSERVED_0C,
    field_10: EVENT_BANK,
    ring_slot_bytes: RING_SLOT_BYTES,
    field_44: OBSERVED_44,
    block_count: BLOCKS as u32,
    block_bytes: BLOCK_BYTES,
    field_7c: 0,
    growth_count: 0,
    field_98: OBSERVED_98,
    field_9c: OBSERVED_9C,
};

pub(crate) fn encode_pool(output: &mut [u8; POOL_BYTES], pool: &Pool) -> Result<(), EncodeError> {
    encode_pool_with_parameters(output, pool, &COMPUTE_PARAMETERS)
}

pub(crate) fn encode_pool_with_parameters(
    output: &mut [u8; POOL_BYTES],
    pool: &Pool,
    parameters: &Parameters,
) -> Result<(), EncodeError> {
    if pool.slot > 0xffff {
        return Err(EncodeError::Index);
    }
    // The hardware table keeps the ring address in units of 1 KiB and the table address in
    // units of 64 bytes.
    if pool.ring & 1023 != 0 || pool.ring >> 60 != 0 {
        return Err(EncodeError::Address);
    }
    if pool.block_table & 63 != 0 || pool.block_table >> 50 != 0 {
        return Err(EncodeError::Address);
    }
    if parameters.ring_slot_bytes == 0
        || parameters.ring_slot_bytes & 1023 != 0
        || parameters.ring_slot_bytes >= 1 << 24
        || parameters.block_count == 0
        || parameters.block_bytes == 0
        || parameters.block_bytes & 0xffff != 0
        || parameters.block_bytes >= 1 << 36
    {
        return Err(EncodeError::Size);
    }
    output.fill(0);
    put(output, 0x00, parameters.sequence.to_le_bytes());
    put(output, 0x08, pool.slot.to_le_bytes());
    put(output, 0x0c, parameters.field_0c.to_le_bytes());
    put(output, 0x10, parameters.field_10.to_le_bytes());
    put(output, 0x14, pool.ring.to_le_bytes());
    put(output, 0x1c, parameters.ring_slot_bytes.to_le_bytes());
    put(output, 0x44, parameters.field_44.to_le_bytes());
    put(output, 0x4c, pool.block_table.to_le_bytes());
    put(output, 0x54, parameters.block_count.to_le_bytes());
    put(
        output,
        0x58,
        ((parameters.block_bytes >> 16) as u32).to_le_bytes(),
    );
    put(output, 0x7c, parameters.field_7c.to_le_bytes());
    put(output, 0x88, pool.growth.to_le_bytes());
    put(output, 0x90, parameters.growth_count.to_le_bytes());
    put(output, 0x98, parameters.field_98.to_le_bytes());
    output[0x9c] = parameters.field_9c;
    Ok(())
}

/// Encodes the 128-byte hardware UMA page-pool table entry (halLoadUMADesc).
pub(crate) fn hardware_entry(
    pool: &Pool,
    parameters: &Parameters,
) -> Result<[u64; HARDWARE_ENTRY_WORDS], EncodeError> {
    if pool.slot > 0xffff {
        return Err(EncodeError::Index);
    }
    if pool.ring & 1023 != 0 || pool.ring >> 60 != 0 {
        return Err(EncodeError::Address);
    }
    if pool.block_table & 63 != 0 || pool.block_table >> 50 != 0 {
        return Err(EncodeError::Address);
    }
    if parameters.ring_slot_bytes == 0
        || parameters.ring_slot_bytes & 1023 != 0
        || parameters.ring_slot_bytes >= 1 << 24
        || parameters.block_count == 0
        || parameters.block_bytes == 0
        || parameters.block_bytes & 0xffff != 0
        || parameters.block_bytes >= 1 << 36
    {
        return Err(EncodeError::Size);
    }
    let mut entry = [0u64; HARDWARE_ENTRY_WORDS];
    entry[0] = ((parameters.ring_slot_bytes << 40) & 0xfffc_0000_0000_0000) | (pool.ring >> 10);
    entry[3] = TABLE_GLOBAL_0;
    entry[9] = parameters.field_44;
    entry[10] = ((parameters.block_bytes >> 16) << 44) | (pool.block_table >> 6);
    entry[11] = u64::from(parameters.block_count);
    Ok(entry)
}

/// Encodes the table that names the GPU address of each block.
pub(crate) fn encode_block_table(
    output: &mut [u8; BLOCKS * 4],
    blocks: &[u64; BLOCKS],
) -> Result<(), EncodeError> {
    for (index, &block) in blocks.iter().enumerate() {
        let unit = block >> BLOCK_ADDRESS_SHIFT;
        if block & ((1 << BLOCK_ADDRESS_SHIFT) - 1) != 0 || unit > u32::MAX.into() {
            return Err(EncodeError::Address);
        }
        put(output, index * 4, (unit as u32).to_le_bytes());
    }
    Ok(())
}
