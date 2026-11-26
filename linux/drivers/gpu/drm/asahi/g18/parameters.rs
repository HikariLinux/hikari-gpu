// SPDX-License-Identifier: MIT

use core::ops::Range;

use crate::fw::g18::{parameter, EncodeError};

use super::layout::{Placement, PAGE};

#[derive(Debug, Copy, Clone)]
pub(crate) struct Sizes {
    pub(crate) slots: u32,
    pub(crate) scenes: u32,
    pub(crate) metric_stride: u64,
    pub(crate) scene_stride: u64,
    pub(crate) block_capacity: u32,
    pub(crate) block_bytes: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct Parameters<const N: usize> {
    pub(crate) state: Placement,
    pub(crate) counter: Placement,
    pub(crate) control: Placement,
    pub(crate) slots: Placement,
    pub(crate) metrics: Placement,
    pub(crate) block_table: Placement,
    pub(crate) page_list: Placement,
    pub(crate) scenes: Placement,
    pub(crate) discard: Placement,
    pub(crate) blocks: [Placement; N],
    pub(crate) sizes: Sizes,
    heap: u64,
}

struct Space {
    firmware: Range<u64>,
    gpu: Range<u64>,
}

impl Space {
    fn take(&mut self, bytes: u64, gpu_alignment: Option<u64>) -> Option<Placement> {
        let bytes = bytes.checked_next_multiple_of(PAGE)?;
        let firmware = self.firmware.start;
        let firmware_end = firmware.checked_add(bytes)?;
        if bytes == 0 || firmware_end > self.firmware.end {
            return None;
        }
        let gpu = if let Some(alignment) = gpu_alignment {
            let start = self.gpu.start.checked_next_multiple_of(alignment)?;
            let end = start.checked_add(bytes)?;
            if end > self.gpu.end {
                return None;
            }
            self.gpu.start = end;
            Some(start)
        } else {
            None
        };
        self.firmware.start = firmware_end;
        Some(Placement {
            firmware,
            gpu,
            bytes,
        })
    }
}

impl<const N: usize> Parameters<N> {
    pub(crate) fn new(
        firmware: Range<u64>,
        gpu: Range<u64>,
        heap: u64,
        sizes: Sizes,
    ) -> Option<Self> {
        for range in [&firmware, &gpu] {
            if range.start % PAGE != 0 || range.end % PAGE != 0 || range.start >= range.end {
                return None;
            }
        }
        if N == 0
            || N >= sizes.block_capacity as usize
            || sizes.slots == 0
            || sizes.scenes == 0
            || sizes.metric_stride < 4
            || !sizes.metric_stride.is_power_of_two()
            || sizes.scene_stride == 0
            || sizes.scene_stride % 64 != 0
            || sizes.block_bytes == 0
            || sizes.block_bytes > 0x80000
            || u64::from(sizes.block_bytes) % parameter::PAGE_BYTES != 0
            || heap % parameter::PAGE_BYTES != 0
            || gpu.start < heap
            || gpu.end.checked_sub(heap)? > 1 << 40
        {
            return None;
        }
        let records = u64::from(sizes.slots).checked_mul(parameter::SLOT_BYTES as u64)?;
        let pages_per_block = u64::from(sizes.block_bytes) / parameter::PAGE_BYTES;
        let page_bytes = u64::from(sizes.block_capacity)
            .checked_mul(pages_per_block)?
            .checked_mul(4)?;
        let mut space = Space { firmware, gpu };
        let state = space.take(parameter::STATE_BYTES as u64, None)?;
        let counter = Placement {
            firmware: 0,
            gpu: None,
            bytes: PAGE,
        };
        let control = space.take(parameter::CONTROL_BYTES as u64, None)?;
        let slots = Placement {
            firmware: 0,
            gpu: None,
            bytes: records.checked_add(64)?.checked_next_multiple_of(PAGE)?,
        };
        let metrics = space.take(
            u64::from(sizes.slots).checked_mul(sizes.metric_stride)?,
            Some(PAGE),
        )?;
        let block_table = space.take(u64::from(sizes.block_capacity) * 8, None)?;
        let page_list = space.take(page_bytes, Some(PAGE))?;
        u32::try_from(page_list.bytes).ok()?;
        let scenes = space.take(
            u64::from(sizes.scenes).checked_mul(sizes.scene_stride)?,
            Some(PAGE),
        )?;
        let discard = space.take(parameter::PAGE_BYTES, Some(parameter::PAGE_BYTES))?;
        let mut blocks = [discard; N];
        for block in &mut blocks {
            *block = space.take(u64::from(sizes.block_bytes), Some(parameter::PAGE_BYTES))?;
        }
        Some(Self {
            state,
            counter,
            control,
            slots,
            metrics,
            block_table,
            page_list,
            scenes,
            discard,
            blocks,
            sizes,
            heap,
        })
    }

    pub(crate) fn buffers(&self) -> impl Iterator<Item = Placement> + '_ {
        [
            self.state,
            self.counter,
            self.control,
            self.slots,
            self.metrics,
            self.block_table,
            self.page_list,
            self.scenes,
            self.discard,
        ]
        .into_iter()
        .chain(self.blocks.iter().copied())
    }

    pub(crate) fn block_offsets(&self) -> [u64; N] {
        self.blocks.map(|block| block.gpu.unwrap() - self.heap)
    }

    pub(crate) fn state(
        &self,
        id: u32,
        flags: u32,
        field_7c: u32,
        field_80: u32,
    ) -> parameter::State {
        parameter::State {
            id,
            flags,
            page_list_firmware: self.page_list.firmware,
            page_list_gpu: self.page_list.gpu.unwrap(),
            page_list_bytes: self.page_list.bytes as u32,
            page_count: N as u32 * (self.sizes.block_bytes / parameter::PAGE_BYTES as u32),
            block_capacity: self.sizes.block_capacity,
            block_head: N as u32,
            block_tail: 0,
            block_table_firmware: self.block_table.firmware,
            block_control_firmware: self.control.firmware,
            block_bytes: self.sizes.block_bytes,
            counter_firmware: self.counter.firmware,
            field_7c,
            field_80,
            discard_page: self.discard.gpu.unwrap() - self.heap,
        }
    }

    pub(crate) fn records_end(&self) -> u64 {
        self.slots.firmware + u64::from(self.sizes.slots) * parameter::SLOT_BYTES as u64
    }

    pub(crate) fn slot(&self, index: u32, sequence: u64) -> Result<parameter::Slot, EncodeError> {
        if index >= self.sizes.slots {
            return Err(EncodeError::Index);
        }
        let metric = u64::from(index) * self.sizes.metric_stride;
        let scene = u64::from(index % self.sizes.scenes) * self.sizes.scene_stride;
        Ok(parameter::Slot {
            metrics_gpu: self.metrics.gpu.unwrap() + metric,
            metrics_firmware: self.metrics.firmware + metric,
            scene_address: self.scenes.gpu.unwrap() - self.heap + scene,
            extra_scene_address: 0,
            control_firmware: self.control.firmware + 64,
            field_4c: sequence,
        })
    }

    pub(crate) fn encode_slots(
        &self,
        output: &mut [u8],
        selected: u32,
        sequence: u64,
    ) -> Result<(), EncodeError> {
        if output.len() as u64 != self.slots.bytes {
            return Err(EncodeError::Size);
        }
        if selected >= self.sizes.slots {
            return Err(EncodeError::Index);
        }
        output.fill(0);
        for index in 0..self.sizes.slots {
            let slot = self.slot(index, if index == selected { sequence } else { 0 })?;
            let start = index as usize * parameter::SLOT_BYTES;
            parameter::encode_slot(
                (&mut output[start..start + parameter::SLOT_BYTES])
                    .try_into()
                    .unwrap(),
                &slot,
            );
        }
        Ok(())
    }
}
