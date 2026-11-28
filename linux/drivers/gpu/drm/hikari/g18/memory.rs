// SPDX-License-Identifier: MIT

//! The firmware image that the bootloader installed while the GPU cluster was off.

use kernel::{
    io::{
        memremap::{
            CacheType,
            MemRemap, //
        },
        Io,
        PhysAddr,
        Region,
        SysMem, //
    },
    prelude::*,
    sync::barrier::{
        dma_mb,
        ordering::{
            Full,
            Read,
            Write, //
        }, //
    }, //
};

use crate::{
    fw::g18::{
        dm,
        event, //
    },
    pgtable::UAT_PGSZ, //
};

use super::role::RoleId;
use crate::fw::g18::ksm::DataMaster;

const STATUS_BYTES: usize = 0x20;
const DM_STATE_BYTES: usize = 0x30;
const DM_DONE: usize = 0x00;
const DM_SEEN: usize = 0x10;
const DM_WRITE: usize = 0x20;

/// Offsets into the image of the objects the host reads and writes.
#[derive(Debug, Copy, Clone)]
pub(crate) struct ImageLayout {
    pub(crate) status: [u32; 2],
    pub(crate) dm_state: u32,
    pub(crate) dm_ring: u32,
    pub(crate) render_dm: Option<[(u32, u32); 2]>,
    pub(crate) event_state: u32,
    pub(crate) event_ring: u32,
}

/// Boot status words of one coprocessor.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Status {
    trace: u32,
    cold: u32,
    unk_8: u32,
    m1: u32,
    m2: u32,
    unk_1c: u32,
}

impl Status {
    /// The coprocessor never ran on this image.
    pub(crate) fn is_cold(&self) -> bool {
        *self
            == Status {
                trace: 0,
                cold: 1,
                unk_8: 0,
                m1: 0,
                m2: 0,
                unk_1c: 0,
            }
    }

    /// The coprocessor finished its initialization.
    pub(crate) fn is_ready(&self) -> bool {
        self.trace == 0 && self.cold == 1 && self.m2 == 1
    }
}

pub(crate) struct FirmwareImage {
    map: MemRemap,
    start: PhysAddr,
    layout: ImageLayout,
}

impl FirmwareImage {
    /// Maps the image at `start`.
    ///
    /// # Safety
    ///
    /// While the returned value exists, the range must be reserved memory that holds the installed
    /// image, with no CPU mapping that is not write-back cacheable. Only this driver and the GPU
    /// coprocessors may access it.
    pub(crate) unsafe fn new(start: PhysAddr, size: usize, layout: ImageLayout) -> Result<Self> {
        let slice_ok = |offset: u32, bytes: usize, align: usize| {
            let offset = offset as usize;
            offset % align == 0 && offset <= size && bytes <= size - offset
        };
        if (start as usize | size) % UAT_PGSZ != 0 {
            return Err(EINVAL);
        }
        if !layout.status.iter().all(|&s| slice_ok(s, STATUS_BYTES, 4))
            || !slice_ok(layout.dm_state, DM_STATE_BYTES, 4)
            || !slice_ok(
                layout.dm_ring,
                dm::RING_ENTRIES as usize * dm::ENTRY_BYTES,
                8,
            )
            || !slice_ok(layout.event_state, event::STATE_BYTES, 4)
            || !slice_ok(layout.event_ring, event::RING_BYTES, 8)
        {
            return Err(EINVAL);
        }
        if let Some(channels) = layout.render_dm {
            for (state, ring) in channels {
                if !slice_ok(state, DM_STATE_BYTES, 4)
                    || !slice_ok(ring, dm::RING_ENTRIES as usize * dm::ENTRY_BYTES, 8)
                {
                    return Err(EINVAL);
                }
            }
        }
        // SAFETY: By the safety requirements of this function.
        let map = unsafe { MemRemap::new(start, size, CacheType::WriteBack) }?;
        Ok(Self { map, start, layout })
    }

    /// Returns `offset` as an index into the image if `bytes` bytes at it lie inside the image
    /// and `offset` is a multiple of `align`.
    pub(crate) fn slice(&self, offset: u64, bytes: usize, align: usize) -> Result<usize> {
        let offset = usize::try_from(offset)?;
        let size = self.map.size();
        if offset % align != 0 || offset > size || bytes > size - offset {
            return Err(EINVAL);
        }
        Ok(offset)
    }

    /// Physical address of the image byte at `offset`.
    pub(crate) fn phys(&self, offset: usize) -> PhysAddr {
        self.start + offset as PhysAddr
    }

    /// Offset into the image of the `bytes` bytes at physical address `phys`.
    pub(crate) fn offset_of(&self, phys: PhysAddr, bytes: usize) -> Result<usize> {
        self.slice(phys.checked_sub(self.start).ok_or(EINVAL)?, bytes, 1)
    }

    fn view(&self) -> SysMem<'_, Region> {
        let region = Region::ptr_from_raw_parts_mut(self.map.as_ptr(), self.map.size());
        // SAFETY: The mapping is page aligned, a multiple of the page size, and lives as long as
        // `self`.
        unsafe { SysMem::new(region) }
    }

    /// Reads a word that the firmware or the GPU may be writing.
    pub(crate) fn read32(&self, offset: usize) -> Result<u32> {
        dma_mb(Read);
        self.view().try_read32(offset)
    }

    pub(crate) fn read64(&self, offset: usize) -> Result<u64> {
        dma_mb(Read);
        self.view().try_read64(offset)
    }

    /// Reads an unaligned little-endian `u64` via aligned 64-bit loads.
    pub(crate) fn read64_unaligned(&self, offset: usize) -> Result<u64> {
        let shift = (offset & 7) * 8;
        if shift == 0 {
            return self.read64(offset);
        }
        let aligned = offset & !7;
        let lo = self.read64(aligned)?;
        let hi = self.read64(aligned + 8)?;
        Ok((lo >> shift) | (hi << (64 - shift)))
    }

    /// Writes a 32-bit control word ordered with DMA write barriers for firmware consumption.
    pub(crate) fn write32_ordered(&self, offset: usize, value: u32) -> Result {
        dma_mb(Write);
        self.view().try_write32(value, offset)?;
        dma_mb(Write);
        Ok(())
    }

    /// Initializes one unowned PB entry before cold GPU startup.
    pub(crate) fn initialize_parameter_buffer(
        &self,
        table: u32,
        index: u32,
        descriptor: [u64; 2],
    ) -> Result {
        let table = self.slice(table.into(), UAT_PGSZ, UAT_PGSZ)?;
        if index >= 256 {
            return Err(EINVAL);
        }
        let entry = table + index as usize * 16;
        if self.read64(entry)? != 0 || self.read64(entry + 8)? != 0 {
            return Err(EBUSY);
        }
        let view = self.view();
        view.try_write64(descriptor[0], entry)?;
        view.try_write64(descriptor[1], entry + 8)?;
        dma_mb(Write);
        if self.read64(entry)? != descriptor[0] || self.read64(entry + 8)? != descriptor[1] {
            return Err(EPROTO);
        }
        Ok(())
    }

    /// Initializes one unowned hardware UMA page-pool entry before cold GPU startup.
    pub(crate) fn initialize_uma_pool(
        &self,
        table: u32,
        slot: u32,
        entry: &[u64; crate::fw::g18::uma::HARDWARE_ENTRY_WORDS],
    ) -> Result {
        let table = self.slice(table.into(), crate::fw::g18::uma::TABLE_BYTES, UAT_PGSZ)?;
        if slot >= 256 {
            return Err(EINVAL);
        }
        let base = table + slot as usize * crate::fw::g18::uma::HARDWARE_ENTRY_BYTES;
        for index in 0..entry.len() {
            if self.read64(base + index * 8)? != 0 {
                return Err(EBUSY);
            }
        }
        let view = self.view();
        for (index, &word) in entry.iter().enumerate() {
            view.try_write64(word, base + index * 8)?;
        }
        dma_mb(Write);
        for (index, &word) in entry.iter().enumerate() {
            if self.read64(base + index * 8)? != word {
                return Err(EPROTO);
            }
        }
        Ok(())
    }

    /// The host's end of a ring of `entries` entries that the firmware fills and the host does
    /// not read, whose state is at `state`.
    pub(crate) fn telemetry_ring(&self, state: u32, entries: u32) -> Result<event::Reader> {
        if entries == 0 {
            return Err(EINVAL);
        }
        let state = self.slice(state.into(), event::STATE_BYTES, 4)?;
        Ok(event::Reader::new(state, entries))
    }

    /// The host's end of the ring through which GFX reports events.
    pub(crate) fn event_ring(&self) -> event::Ring {
        event::Ring::new(
            self.layout.event_state as usize,
            self.layout.event_ring as usize,
        )
    }

    pub(crate) fn status(&self, role: RoleId) -> Result<Status> {
        let base = self.layout.status[role as usize] as usize;
        Ok(Status {
            trace: self.read32(base)?,
            cold: self.read32(base + 0x04)?,
            unk_8: self.read32(base + 0x08)?,
            m1: self.read32(base + 0x10)?,
            m2: self.read32(base + 0x14)?,
            unk_1c: self.read32(base + 0x1c)?,
        })
    }

    /// Data master ring indices: up to where the firmware completed entries, up to where it
    /// fetched them, and up to where the host published them.
    pub(crate) fn dm_indices(&self) -> Result<[u32; 3]> {
        self.dm_indices_for(DataMaster::Compute)
    }

    fn dm_offsets(&self, master: DataMaster) -> Result<(u32, u32)> {
        match master {
            DataMaster::Compute => Ok((self.layout.dm_state, self.layout.dm_ring)),
            _ => Ok(self.layout.render_dm.ok_or(ENODEV)?[master as usize]),
        }
    }

    pub(crate) fn dm_indices_for(&self, master: DataMaster) -> Result<[u32; 3]> {
        let base = self.dm_offsets(master)?.0 as usize;
        Ok([
            self.read32(base + DM_DONE)?,
            self.read32(base + DM_SEEN)?,
            self.read32(base + DM_WRITE)?,
        ])
    }

    /// Whether the firmware consumed every data master ring entry before `index` and none is
    /// pending.
    pub(crate) fn dm_at(&self, index: u32) -> Result<bool> {
        self.dm_at_for(DataMaster::Compute, index)
    }

    pub(crate) fn dm_at_for(&self, master: DataMaster, index: u32) -> Result<bool> {
        Ok(self.dm_indices_for(master)? == [index; 3])
    }

    /// Writes `entry` at index `write` of the data master ring, which must be the index up to
    /// which the host published, and publishes it. Returns the index that follows.
    ///
    /// The caller still has to ring the doorbell.
    pub(crate) fn dm_publish(&self, write: u32, entry: &[u8; dm::ENTRY_BYTES]) -> Result<u32> {
        self.dm_publish_for(DataMaster::Compute, write, entry)
    }

    pub(crate) fn dm_publish_for(
        &self,
        master: DataMaster,
        write: u32,
        entry: &[u8; dm::ENTRY_BYTES],
    ) -> Result<u32> {
        if write >= dm::RING_ENTRIES {
            return Err(ERANGE);
        }
        let (state, ring) = self.dm_offsets(master)?;
        let next = dm::next_entry(write);
        // The firmware has not completed the entry that is `next`: the ring is full
        if self.read32(state as usize + DM_DONE)? == next {
            return Err(EBUSY);
        }
        let view = self.view();
        let slot = ring as usize + write as usize * dm::ENTRY_BYTES;
        for (word, bytes) in entry.chunks_exact(8).enumerate() {
            let mut value = [0; 8];
            value.copy_from_slice(bytes);
            view.try_write64(u64::from_le_bytes(value), slot + word * 8)?;
        }
        // The firmware must not see the index before the entry
        dma_mb(Write);
        view.try_write32(next, state as usize + DM_WRITE)?;
        dma_mb(Write);
        Ok(next)
    }
}

impl event::Memory for FirmwareImage {
    type Error = Error;

    fn read32(&self, offset: usize) -> Result<u32> {
        FirmwareImage::read32(self, offset)
    }

    fn read64(&self, offset: usize) -> Result<u64> {
        FirmwareImage::read64(self, offset)
    }

    fn write32(&self, offset: usize, value: u32) -> Result {
        // Orders the loads of the entry before the store, which a store barrier would not
        dma_mb(Full);
        self.view().try_write32(value, offset)
    }
}
