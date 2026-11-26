// SPDX-License-Identifier: MIT

use super::{put, EncodeError};

pub(crate) const STATE_BYTES: usize = 192;
pub(crate) const SLOT_BYTES: usize = 128;
pub(crate) const CONTROL_BYTES: usize = 128;
pub(crate) const PAGE_BYTES: u64 = 0x8000;

pub(crate) fn initial_descriptor(page_list: u64, pages: u32) -> Result<[u64; 2], EncodeError> {
    if page_list == 0 || page_list & 127 != 0 || page_list >= 1 << 39 {
        return Err(EncodeError::Address);
    }
    if pages == 0 || pages >= 1 << 22 {
        return Err(EncodeError::Size);
    }
    let low = (page_list >> 4) & 0xffff_fff8;
    let high = (((page_list + 0x70_0000_0000) >> 36) & 7) << 28 | u64::from(pages);
    Ok([low | high << 32, 0])
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct State {
    pub(crate) id: u32,
    pub(crate) flags: u32,
    pub(crate) page_list_firmware: u64,
    pub(crate) page_list_gpu: u64,
    pub(crate) page_list_bytes: u32,
    pub(crate) page_count: u32,
    pub(crate) block_capacity: u32,
    pub(crate) block_head: u32,
    pub(crate) block_tail: u32,
    pub(crate) block_table_firmware: u64,
    pub(crate) block_control_firmware: u64,
    pub(crate) block_bytes: u32,
    pub(crate) counter_firmware: u64,
    pub(crate) field_7c: u32,
    pub(crate) field_80: u32,
    pub(crate) discard_page: u64,
}

pub(crate) fn encode_state(
    output: &mut [u8; STATE_BYTES],
    state: &State,
) -> Result<(), EncodeError> {
    if state.page_count == 0
        || state.page_count > state.page_list_bytes / 4
        || state.block_bytes == 0
        || state.block_bytes > 0x80000
        || u64::from(state.block_bytes) % PAGE_BYTES != 0
    {
        return Err(EncodeError::Size);
    }
    if state.block_head >= state.block_capacity || state.block_tail >= state.block_capacity {
        return Err(EncodeError::Index);
    }
    if state.page_list_gpu == 0
        || state.page_list_gpu & 127 != 0
        || state.discard_page & (PAGE_BYTES - 1) != 0
    {
        return Err(EncodeError::Address);
    }
    output.fill(0);
    put(output, 12, state.id.to_le_bytes());
    put(output, 16, state.flags.to_le_bytes());
    put(output, 32, state.page_list_firmware.to_le_bytes());
    put(output, 40, state.page_list_gpu.to_le_bytes());
    put(output, 48, state.page_list_bytes.to_le_bytes());
    put(output, 52, state.page_count.to_le_bytes());
    put(output, 56, state.block_capacity.to_le_bytes());
    put(output, 60, state.block_head.to_le_bytes());
    put(output, 64, state.block_tail.to_le_bytes());
    put(output, 68, state.block_table_firmware.to_le_bytes());
    put(output, 76, state.block_control_firmware.to_le_bytes());
    put(output, 84, (state.page_count - 1).to_le_bytes());
    put(output, 88, state.block_bytes.to_le_bytes());
    put(output, 100, state.counter_firmware.to_le_bytes());
    put(output, 124, state.field_7c.to_le_bytes());
    put(output, 128, state.field_80.to_le_bytes());
    put(output, 132, state.discard_page.to_le_bytes());
    Ok(())
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct Slot {
    pub(crate) metrics_gpu: u64,
    pub(crate) metrics_firmware: u64,
    pub(crate) scene_address: u64,
    pub(crate) extra_scene_address: u64,
    pub(crate) control_firmware: u64,
    pub(crate) field_4c: u64,
}

pub(crate) fn encode_slot(output: &mut [u8; SLOT_BYTES], slot: &Slot) {
    output.fill(0);
    put(output, 0, slot.metrics_gpu.to_le_bytes());
    put(output, 8, slot.metrics_firmware.to_le_bytes());
    put(output, 40, slot.scene_address.to_le_bytes());
    put(output, 48, slot.extra_scene_address.to_le_bytes());
    put(output, 64, slot.control_firmware.to_le_bytes());
    put(output, 76, slot.field_4c.to_le_bytes());
}

pub(crate) fn encode_initial_control(
    output: &mut [u8; CONTROL_BYTES],
    blocks: u32,
    capacity: u32,
) -> Result<(), EncodeError> {
    if blocks == 0 || blocks >= capacity {
        return Err(EncodeError::Index);
    }
    output.fill(0);
    put(output, 0, blocks.to_le_bytes());
    put(output, 4, blocks.to_le_bytes());
    put(output, 96, 1u32.to_le_bytes());
    Ok(())
}

pub(crate) fn encode_block_table(output: &mut [u8], blocks: &[u64]) -> Result<(), EncodeError> {
    if blocks.is_empty() || blocks.len() > output.len() / 8 || output.len() % 8 != 0 {
        return Err(EncodeError::Size);
    }
    if blocks
        .iter()
        .any(|base| base & (PAGE_BYTES - 1) != 0 || *base >= 1 << 40)
    {
        return Err(EncodeError::Address);
    }
    output.fill(0);
    for (index, &base) in blocks.iter().enumerate() {
        put(
            output,
            index * 8,
            ((base / PAGE_BYTES) as u32).to_le_bytes(),
        );
    }
    Ok(())
}

pub(crate) fn encode_page_list(
    output: &mut [u8],
    blocks: &[u64],
    block_bytes: u32,
) -> Result<usize, EncodeError> {
    if blocks.is_empty()
        || block_bytes == 0
        || block_bytes > 0x80000
        || u64::from(block_bytes) % PAGE_BYTES != 0
    {
        return Err(EncodeError::Size);
    }
    let pages = block_bytes as usize / PAGE_BYTES as usize;
    let count = blocks.len().checked_mul(pages).ok_or(EncodeError::Size)?;
    let bytes = count.checked_mul(4).ok_or(EncodeError::Size)?;
    if bytes > output.len() {
        return Err(EncodeError::Size);
    }
    for &base in blocks {
        if base & (PAGE_BYTES - 1) != 0
            || base
                .checked_add(u64::from(block_bytes))
                .ok_or(EncodeError::Address)?
                > 1 << 40
        {
            return Err(EncodeError::Address);
        }
    }
    for (index, &base) in blocks.iter().enumerate() {
        for page in 0..pages {
            put(
                output,
                (index * pages + page) * 4,
                ((base / PAGE_BYTES) as u32 + page as u32).to_le_bytes(),
            );
        }
    }
    Ok(count)
}
