// SPDX-License-Identifier: MIT

//! A GPU address space that the host owns: its lower-half page table and its slot in the table
//! of translation table bases (GPTBAT).
//!
//! A context is built privately and published before any work can use its slot. Live mappings
//! use empty entries; replacing a page requires the context's translation to be invalidated.

use core::ops::Range;
use core::sync::atomic::{
    AtomicU64,
    Ordering, //
};

use kernel::{
    io::{
        memremap::{
            CacheType,
            MemRemap, //
        },
        PhysAddr, //
    },
    prelude::*,
    sync::barrier::{
        dma_mb,
        Full,
        Write, //
    }, //
};

use super::tlb;

use crate::{
    mmu::{
        SlotTTBS,
        TTBR_ASID_SHIFT,
        TTBR_VALID,
        UAT_NUM_CTX, //
    },
    pgtable::{
        prot::{Prot, PROT_GPU_FW_SHARED_RW},
        InputWidth,
        UatPageTable,
        UAT_PGMSK,
        UAT_PGSZ, //
    },
};

/// Width of the lower half of a GPU address space.
const GPU_IAS: u32 = 42;
const TTBR_ADDRESS: u64 = (1 << TTBR_ASID_SHIFT) - 1 - TTBR_VALID;

const TABLE_ENTRIES: usize = UAT_PGSZ / 8;
const TABLE_DESCRIPTOR: u64 = 3;
const TABLE_ADDRESS: u64 = ((1 << 48) - 1) & !(UAT_PGMSK as u64);
/// Address bits below the index into a top-level table, and into the table below it.
const ROOT_SHIFT: u32 = 36;
const SLOT_SHIFT: u32 = 25;

/// One page table of a lower half, mapped for the CPU.
struct Table(MemRemap);

impl Table {
    /// # Safety
    ///
    /// While the returned value exists, the page at `phys` must be a page table that stays
    /// allocated or reserved, with no CPU mapping that is not write-back cacheable. Others may
    /// only change it by single aligned 64-bit writes.
    unsafe fn new(phys: PhysAddr) -> Result<Self> {
        // SAFETY: By the safety requirements of this function.
        Ok(Self(unsafe {
            MemRemap::new(phys, UAT_PGSZ, CacheType::WriteBack)
        }?))
    }

    fn entry(&self, va: u64, shift: u32) -> Result<&AtomicU64> {
        // SAFETY: Any 64-bit values are valid entries, and by the safety requirements of
        // `new()` everything else that writes the page does so with single aligned 64-bit
        // writes.
        let entries: &[AtomicU64; TABLE_ENTRIES] = unsafe { self.0.as_ref() }?;
        Ok(&entries[(va >> shift) as usize % TABLE_ENTRIES])
    }

    /// Maps the table that the entry for `va` names. Fails with [`EINVAL`] if it names none.
    ///
    /// # Safety
    ///
    /// As [`Self::new()`], for every table the entry can name.
    unsafe fn below(&self, va: u64, shift: u32) -> Result<Self> {
        let descriptor = self.entry(va, shift)?.load(Ordering::Relaxed);
        if descriptor & TABLE_DESCRIPTOR != TABLE_DESCRIPTOR {
            return Err(EINVAL);
        }
        // SAFETY: By the safety requirements of this function.
        unsafe { Self::new(descriptor & TABLE_ADDRESS) }
    }
}

/// A leaf table of a context that context 0 was given as well.
struct Shared {
    /// The table of context 0 that names the leaf table.
    parent: Table,
    va: u64,
    descriptor: u64,
}

/// The table that gives each GPU context its two translation table bases.
pub(crate) struct Gptbat {
    map: MemRemap,
}

impl Gptbat {
    /// # Safety
    ///
    /// While the returned value exists, the page at `phys` must be the reserved GPTBAT of the
    /// GPU, with no CPU mapping that is not write-back cacheable. Others may only change it by
    /// single aligned 64-bit writes.
    pub(crate) unsafe fn new(phys: PhysAddr) -> Result<Self> {
        if phys & UAT_PGMSK as PhysAddr != 0 {
            return Err(EINVAL);
        }
        Ok(Self {
            // SAFETY: By the safety requirements of this function.
            map: unsafe { MemRemap::new(phys, UAT_PGSZ, CacheType::WriteBack) }?,
        })
    }

    fn slots(&self) -> Result<&[SlotTTBS; UAT_NUM_CTX]> {
        // SAFETY: Any 64-bit values are valid slots, and by the safety requirements of `new()`
        // everything else that writes the page does so with single aligned 64-bit writes.
        unsafe { self.map.as_ref() }
    }

    /// Address of the table that a base of context 0 names.
    ///
    /// Fails with [`EINVAL`] unless the bootloader installed it for context 0.
    fn root(ttb: u64) -> Result<PhysAddr> {
        let root = ttb & TTBR_ADDRESS;
        if ttb != root | TTBR_VALID || root == 0 || root & UAT_PGMSK as u64 != 0 {
            return Err(EINVAL);
        }
        Ok(root)
    }

    /// Address of the upper-half table of context 0, which translates the firmware window.
    pub(crate) fn firmware_root(&self) -> Result<PhysAddr> {
        Self::root(self.slots()?[0].ttb1.load(Ordering::Relaxed))
    }

    /// Address of the lower-half table of context 0.
    fn context0_root(&self) -> Result<PhysAddr> {
        Self::root(self.slots()?[0].ttb0.load(Ordering::Relaxed))
    }
}

pub(crate) struct GpuContext {
    gptbat: Gptbat,
    slot: usize,
    oas: u32,
    /// The bases this context put in its slot.
    published: Option<(u64, u64)>,
    shared: Option<Shared>,
    table: UatPageTable,
    ranges: KVec<Range<u64>>,
}

impl GpuContext {
    /// Prepares context `slot`, which must be unused. Writes nothing to the GPTBAT.
    ///
    /// # Safety
    ///
    /// - Nothing may submit work using `slot` before [`Self::publish()`] returns.
    /// - Nothing else may write this slot while the context exists.
    /// - After publication, the context is dropped only after the cluster is off. Otherwise it
    ///   is given to [`Self::retain()`].
    pub(crate) unsafe fn new(gptbat: Gptbat, slot: u32, oas: u32) -> Result<Self> {
        let slot = slot as usize;
        if slot == 0 || slot >= UAT_NUM_CTX {
            return Err(EINVAL);
        }
        let bases = &gptbat.slots()?[slot];
        if bases.ttb0.load(Ordering::Relaxed) != 0 || bases.ttb1.load(Ordering::Relaxed) != 0 {
            pr_err!("GpuContext::new: context {} is in use\n", slot);
            return Err(EBUSY);
        }
        Ok(Self {
            table: UatPageTable::new(InputWidth::new(GPU_IAS).ok_or(EINVAL)?, oas)?,
            gptbat,
            slot,
            oas,
            published: None,
            shared: None,
            ranges: KVec::new(),
        })
    }

    /// Maps `va` to the memory at `phys`, readable and writable by the GPU and the firmware.
    ///
    /// # Safety
    ///
    /// The memory must stay allocated or reserved, and must not be used for anything the GPU may
    /// not read or overwrite, until the context is dropped, or forever if it is retained.
    pub(crate) unsafe fn map(&mut self, va: Range<u64>, phys: PhysAddr) -> Result {
        if self.published.is_some() {
            return Err(EBUSY);
        }
        // SAFETY: By the safety requirements of this function.
        unsafe { self.map_range(va, phys) }
    }

    /// Maps `va` to the memory at `phys` with explicit page protection `prot`.
    ///
    /// # Safety
    ///
    /// As [`Self::map()`].
    pub(crate) unsafe fn map_prot(
        &mut self,
        va: Range<u64>,
        phys: PhysAddr,
        prot: Prot,
    ) -> Result {
        if self.published.is_some() {
            return Err(EBUSY);
        }
        // SAFETY: By the safety requirements of this function.
        unsafe { self.map_range_prot(va, phys, prot, false) }
    }

    /// Maps consecutive addresses from `va` to `segments`, each an address and a length, before
    /// or after publication. Maps all of them or none.
    ///
    /// Only for addresses that nothing is mapped at: the GPU then has no translation cached
    /// that this would replace. In the slot shared with context 0 it appears there as well.
    ///
    /// # Safety
    ///
    /// As [`Self::map()`].
    pub(crate) unsafe fn map_segments(
        &mut self,
        va: u64,
        segments: &[(PhysAddr, usize)],
    ) -> Result {
        // SAFETY: Forwarded with the same safety requirements.
        unsafe { self.map_segments_prot(va, segments, PROT_GPU_FW_SHARED_RW, false) }
    }

    /// Maps consecutive addresses from `va` to `segments` with explicit page protection `prot`.
    /// When `single_page` is true, `segments` must contain one entry `(phys, total_range)` and
    /// `phys` is repeated across every page in `va..va + total_range`.
    ///
    /// # Safety
    ///
    /// As [`Self::map()`].
    pub(crate) unsafe fn map_segments_prot(
        &mut self,
        va: u64,
        segments: &[(PhysAddr, usize)],
        prot: Prot,
        single_page: bool,
    ) -> Result {
        let recorded = self.ranges.len();
        let mut next = va;
        let mut result = Ok(());
        for &(phys, len) in segments {
            let Some(end) = next.checked_add(len as u64) else {
                result = Err(EINVAL);
                break;
            };
            // SAFETY: By the safety requirements of this function.
            result = unsafe { self.map_range_prot(next..end, phys, prot, single_page) };
            if result.is_err() {
                break;
            }
            next = end;
        }
        if let Err(e) = result {
            // Nothing was told these addresses yet, so clearing the entries is enough. The
            // last range may be written in part.
            let mut cleared = true;
            for range in &self.ranges[recorded..] {
                cleared &= self.table.unmap_pages(range.clone()).is_ok();
            }
            if cleared {
                self.ranges.truncate(recorded);
            } else {
                pr_err!("GpuContext: mapping at {:#x} left in part\n", va);
            }
            return Err(e);
        }
        if self.published.is_some() {
            // A walker must see the entries before anything that tells it to use the addresses
            dma_mb(Full);
        }
        Ok(())
    }

    /// Replaces the single page mapped at `va` by the page at `phys`, in a context that is
    /// published and may have run work that used the old page.
    ///
    /// Clears the entry, completes that with [`tlb::sync_context_unmap()`], then maps the new
    /// page. With `invalidate` false the invalidation is left out, as a control experiment.
    /// The old page may stay in use through a cached translation: the caller keeps it
    /// allocated. Not for the slot shared with context 0, where one invalidation is not enough.
    ///
    /// # Safety
    ///
    /// As [`Self::map()`], for the new page.
    pub(crate) unsafe fn replace_live(
        &mut self,
        va: u64,
        phys: PhysAddr,
        invalidate: bool,
    ) -> Result {
        if self.published.is_none() {
            return Err(EINVAL);
        }
        let range = va..va.checked_add(UAT_PGSZ as u64).ok_or(EINVAL)?;
        let last = phys.checked_add(UAT_PGSZ as u64 - 1).ok_or(ERANGE)?;
        if phys & UAT_PGMSK as u64 != 0 || last >> self.oas != 0 {
            return Err(ERANGE);
        }
        let shared = self
            .shared
            .as_ref()
            .is_some_and(|shared| shared.va >> SLOT_SHIFT == va >> SLOT_SHIFT);
        if shared || !self.ranges.contains(&range) {
            return Err(EINVAL);
        }
        self.table.unmap_pages(range.clone())?;
        tlb::sync_context_unmap(self.slot as u8, va, invalidate);
        self.table
            .map_pages(range, phys, PROT_GPU_FW_SHARED_RW, false)?;
        dma_mb(Full);
        Ok(())
    }

    fn in_shared_slot(&self, va: &Range<u64>) -> bool {
        self.shared.as_ref().is_some_and(|shared| {
            let slot = shared.va >> SLOT_SHIFT;
            va.start >> SLOT_SHIFT <= slot && slot <= (va.end - 1) >> SLOT_SHIFT
        })
    }

    /// Whether `va` is whole pages of this address space that map nothing and lie outside the
    /// slot shared with context 0.
    pub(crate) fn is_free(&self, va: &Range<u64>) -> bool {
        (va.start | va.end) & UAT_PGMSK as u64 == 0
            && va.start >= UAT_PGSZ as u64
            && va.start < va.end
            && va.end <= 1 << GPU_IAS
            && !self.in_shared_slot(va)
            && !self
                .ranges
                .iter()
                .any(|r| va.start < r.end && r.start < va.end)
    }

    /// Withdraws what [`Self::map_segments()`] mapped in `va`, which must be whole mappings
    /// outside the slot shared with context 0, and completes that for every page with
    /// [`tlb::sync_context_unmap()`]. Other contexts are not touched.
    ///
    /// The caller guarantees that no unfinished work names these addresses. The pages may be
    /// released once this returned without error. On error some entries may be cleared; the
    /// pages must then be kept as if nothing was withdrawn.
    pub(crate) fn unmap_live(&mut self, va: Range<u64>) -> Result {
        if va.start >= va.end || self.in_shared_slot(&va) {
            return Err(EINVAL);
        }
        let inside = |r: &Range<u64>| va.start <= r.start && r.end <= va.end;
        let mut covered = 0;
        for r in self.ranges.iter() {
            if inside(r) {
                covered += r.end - r.start;
            } else if va.start < r.end && r.start < va.end {
                return Err(EINVAL);
            }
        }
        if covered != va.end - va.start {
            return Err(EINVAL);
        }
        for index in 0..self.ranges.len() {
            let range = self.ranges[index].clone();
            if inside(&range) {
                self.table.unmap_pages(range)?;
            }
        }
        if self.published.is_some() {
            tlb::sync_context_unmap_range(self.slot as u8, va.start, va.end, UAT_PGSZ as u64);
        }
        let mut kept = 0;
        for index in 0..self.ranges.len() {
            let range = self.ranges[index].clone();
            if !inside(&range) {
                self.ranges[kept] = range;
                kept += 1;
            }
        }
        self.ranges.truncate(kept);
        Ok(())
    }

    /// # Safety
    ///
    /// As [`Self::map()`].
    unsafe fn map_range(&mut self, va: Range<u64>, phys: PhysAddr) -> Result {
        // SAFETY: By the safety requirements of this function.
        unsafe { self.map_range_prot(va, phys, PROT_GPU_FW_SHARED_RW, false) }
    }

    unsafe fn map_range_prot(
        &mut self,
        va: Range<u64>,
        phys: PhysAddr,
        prot: Prot,
        single_page: bool,
    ) -> Result {
        let mask = UAT_PGMSK as u64;
        if (va.start | va.end | phys) & mask != 0
            || va.start < UAT_PGSZ as u64
            || va.start >= va.end
            || va.end > 1 << GPU_IAS
        {
            return Err(EINVAL);
        }
        let phys_span = if single_page {
            UAT_PGSZ as u64 - 1
        } else {
            va.end - va.start - 1
        };
        let last = phys.checked_add(phys_span).ok_or(ERANGE)?;
        if last >> self.oas != 0 {
            return Err(ERANGE);
        }
        if self
            .ranges
            .iter()
            .any(|r| va.start < r.end && r.start < va.end)
        {
            return Err(EBUSY);
        }
        // Recorded first, so that drop also clears a mapping that failed halfway
        self.ranges.push(va.clone(), GFP_KERNEL)?;
        self.table.map_pages(va, phys, prot, single_page)
    }

    /// Puts the context in its slot, with the firmware window of context 0 as its upper half,
    /// and ends the mapping phase.
    ///
    /// Fails with [`EBUSY`], leaving the slot as found, if the slot was taken meanwhile.
    pub(crate) fn publish(&mut self) -> Result {
        if self.published.is_some() {
            return Err(EBUSY);
        }
        let asid = (self.slot as u64) << TTBR_ASID_SHIFT;
        let ttb0 = self.table.ttb() | TTBR_VALID | asid;
        let ttb1 = self.gptbat.firmware_root()? | TTBR_VALID | asid;
        let bases = &self.gptbat.slots()?[self.slot];
        let claim = |base: &AtomicU64, value| {
            base.compare_exchange(0, value, Ordering::Relaxed, Ordering::Relaxed)
                .map_err(|_| EBUSY)
        };
        // A walker must not see the bases before the tables
        dma_mb(Write);
        claim(&bases.ttb1, ttb1)?;
        if let Err(e) = claim(&bases.ttb0, ttb0) {
            let _ = bases
                .ttb1
                .compare_exchange(ttb1, 0, Ordering::Relaxed, Ordering::Relaxed);
            return Err(e);
        }
        dma_mb(Write);
        self.published = Some((ttb0, ttb1));
        Ok(())
    }

    /// Makes what this context maps in the 32 MiB slot that holds `window` appear in context 0
    /// as well, at the same addresses, by giving context 0 the same leaf table.
    ///
    /// The hardware reads its queue and the register writes of a job before those writes
    /// select the job's context, so such objects must be in the context it starts from.
    ///
    /// Fails with [`EBUSY`], writing nothing, if context 0 maps anything in that slot, and with
    /// [`EINVAL`] if `window` is not inside one slot or this context maps nothing there.
    ///
    /// # Safety
    ///
    /// - The lower-half tables of context 0 are reserved memory that nothing else writes.
    /// - Nothing uses context 0 yet: the GPU cluster is off.
    /// - Everything this context maps in the slot, now or later, may be read and written
    ///   through context 0.
    pub(crate) unsafe fn share_with_context0(&mut self, window: Range<u64>) -> Result {
        if self.published.is_some() || self.shared.is_some() {
            return Err(EBUSY);
        }
        let last = window.end.checked_sub(1).ok_or(EINVAL)?;
        if window.start > last
            || last >> GPU_IAS != 0
            || window.start >> SLOT_SHIFT != last >> SLOT_SHIFT
        {
            return Err(EINVAL);
        }
        let va = window.start;
        // SAFETY: The tables of this context are pages that `self.table` owns and only frees
        // on drop.
        let ours = unsafe { Table::new(self.table.ttb())?.below(va, ROOT_SHIFT) }?;
        let descriptor = ours.entry(va, SLOT_SHIFT)?.load(Ordering::Relaxed);
        if descriptor & TABLE_DESCRIPTOR != TABLE_DESCRIPTOR {
            return Err(EINVAL);
        }
        // SAFETY: By the safety requirements of this function.
        let parent = unsafe { Table::new(self.gptbat.context0_root()?)?.below(va, ROOT_SHIFT) }?;
        // A walker must not see the leaf table before its entries
        dma_mb(Write);
        if parent
            .entry(va, SLOT_SHIFT)?
            .compare_exchange(0, descriptor, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            pr_err!("GpuContext: context 0 already maps the slot of {:#x}\n", va);
            return Err(EBUSY);
        }
        dma_mb(Write);
        self.shared = Some(Shared {
            parent,
            va,
            descriptor,
        });
        Ok(())
    }

    /// Reads the level-1 descriptor for the 32 MiB L2 slot at `slot_va`.
    pub(crate) fn l2_descriptor(&mut self, slot_va: u64) -> Result<u64> {
        self.table.l2_descriptor(slot_va)
    }

    /// Switches this hardware context slot's GPTBAT `ttb0` root to `root_phys` in O(1),
    /// invalidating all cached translations and walk-cache entries for this ASID.
    ///
    /// Caller guarantees no GPU work is currently in flight on `self.slot`.
    pub(crate) fn switch_ttb0(&mut self, root_phys: PhysAddr) -> Result {
        let Some((cur_ttb0, ttb1)) = self.published else {
            return Err(EINVAL);
        };
        let asid = (self.slot as u64) << TTBR_ASID_SHIFT;
        let new_ttb0 = root_phys | TTBR_VALID | asid;
        if cur_ttb0 == new_ttb0 {
            return Ok(());
        }
        let bases = &self.gptbat.slots()?[self.slot];
        dma_mb(Write);
        bases.ttb0.store(new_ttb0, Ordering::Release);
        tlb::sync_context_asid(self.slot as u8);
        self.published = Some((new_ttb0, ttb1));
        Ok(())
    }

    /// Restores this hardware context slot's GPTBAT `ttb0` back to its own permanent default table.
    pub(crate) fn restore_default_ttb0(&mut self) -> Result {
        let root = self.table.ttb();
        self.switch_ttb0(root)
    }

    /// Keeps the slot, every table and every page of the context until reboot, for a GPU that
    /// may still run.
    pub(crate) fn retain(self) {
        core::mem::forget(self);
    }
}

/// Independent per-session lower-half UAT address space for O(1) GPTBAT `ttb0` context switching.
///
/// Each DRM client owns its own private `UatPageTable` holding all user BO mappings plus borrowed
/// read-only L2 leaf-table descriptors for shared firmware/UMA ranges and two independent,
/// non-overlapping 32 MiB slot-kernel L2 ranges — one for a resident Render hardware slot and one
/// for a resident Compute hardware slot. A single session can therefore run Render and Compute
/// simultaneously on decoupled hardware slots with zero page-table duplication and O(1) switches.
pub(crate) struct UserAddressSpace {
    table: UatPageTable,
    oas: u32,
    ranges: KVec<Range<u64>>,
    borrowed_l2: KVec<u64>,
    render_slot_va: u64,
    render_attached: bool,
    compute_slot_va: u64,
    compute_attached: bool,
}

impl UserAddressSpace {
    pub(crate) fn new(
        oas: u32,
        shared_l2: &[(u64, u64)],
        render_slot_va: u64,
        compute_slot_va: u64,
    ) -> Result<Self> {
        let mut table = UatPageTable::new(InputWidth::new(GPU_IAS).ok_or(EINVAL)?, oas)?;
        let mut borrowed_l2 = KVec::with_capacity(shared_l2.len(), GFP_KERNEL)?;
        for &(slot_va, desc) in shared_l2 {
            if desc != 0 {
                if let Err(err) = table.set_l2_descriptor(slot_va, desc) {
                    for &prev in borrowed_l2.iter() {
                        let _ = table.set_l2_descriptor(prev, 0);
                    }
                    return Err(err);
                }
                borrowed_l2.push(slot_va, GFP_KERNEL)?;
            }
        }
        if let Err(err) = table
            .ensure_l1(render_slot_va)
            .and_then(|()| table.ensure_l1(compute_slot_va))
        {
            for &prev in borrowed_l2.iter() {
                let _ = table.set_l2_descriptor(prev, 0);
            }
            return Err(err);
        }
        Ok(Self {
            table,
            oas,
            ranges: KVec::new(),
            borrowed_l2,
            render_slot_va,
            render_attached: false,
            compute_slot_va,
            compute_attached: false,
        })
    }

    pub(crate) fn ttb(&self) -> PhysAddr {
        self.table.ttb()
    }

    /// Attaches a Render hardware slot's private 32 MiB kernel L2 leaf table in O(1).
    pub(crate) fn attach_render_l2(&mut self, desc: u64) -> Result {
        self.table.set_l2_descriptor(self.render_slot_va, desc)?;
        self.render_attached = desc != 0;
        dma_mb(Write);
        Ok(())
    }

    /// Detaches any currently attached Render hardware slot's kernel L2 leaf table in O(1).
    pub(crate) fn detach_render_l2(&mut self) {
        if self.render_attached {
            let _ = self.table.set_l2_descriptor(self.render_slot_va, 0);
            self.render_attached = false;
            dma_mb(Write);
        }
    }

    /// Attaches a Compute hardware slot's private 32 MiB kernel L2 leaf table in O(1).
    pub(crate) fn attach_compute_l2(&mut self, desc: u64) -> Result {
        self.table.set_l2_descriptor(self.compute_slot_va, desc)?;
        self.compute_attached = desc != 0;
        dma_mb(Write);
        Ok(())
    }

    /// Detaches any currently attached Compute hardware slot's kernel L2 leaf table in O(1).
    pub(crate) fn detach_compute_l2(&mut self) {
        if self.compute_attached {
            let _ = self.table.set_l2_descriptor(self.compute_slot_va, 0);
            self.compute_attached = false;
            dma_mb(Write);
        }
    }

    fn overlaps_reserved_slot(&self, va: &Range<u64>) -> bool {
        let first_slot = va.start >> SLOT_SHIFT;
        let last_slot = (va.end - 1) >> SLOT_SHIFT;
        let render_slot = self.render_slot_va >> SLOT_SHIFT;
        let compute_slot = self.compute_slot_va >> SLOT_SHIFT;
        if (first_slot <= render_slot && render_slot <= last_slot)
            || (first_slot <= compute_slot && compute_slot <= last_slot)
        {
            return true;
        }
        self.borrowed_l2.iter().any(|&slot_va| {
            let s = slot_va >> SLOT_SHIFT;
            first_slot <= s && s <= last_slot
        })
    }

    pub(crate) fn is_free(&self, va: &Range<u64>) -> bool {
        (va.start | va.end) & UAT_PGMSK as u64 == 0
            && va.start >= UAT_PGSZ as u64
            && va.start < va.end
            && va.end <= 1 << GPU_IAS
            && !self.overlaps_reserved_slot(va)
            && !self
                .ranges
                .iter()
                .any(|r| va.start < r.end && r.start < va.end)
    }

    /// Maps consecutive segments into this session's private UAT page table.
    ///
    /// # Safety
    ///
    /// The caller pins the backing pages until `unmap_range()` or cluster power-off.
    pub(crate) unsafe fn map_segments_prot(
        &mut self,
        va: u64,
        segments: &[(PhysAddr, usize)],
        prot: Prot,
        single_page: bool,
        resident: bool,
    ) -> Result {
        let recorded = self.ranges.len();
        let mut next = va;
        let mut result = Ok(());
        for &(phys, len) in segments {
            let Some(end) = next.checked_add(len as u64) else {
                result = Err(EINVAL);
                break;
            };
            let range = next..end;
            let mask = UAT_PGMSK as u64;
            if (range.start | range.end | phys) & mask != 0
                || range.start < UAT_PGSZ as u64
                || range.start >= range.end
                || range.end > 1 << GPU_IAS
                || self.overlaps_reserved_slot(&range)
            {
                result = Err(EINVAL);
                break;
            }
            let phys_span = if single_page {
                UAT_PGSZ as u64 - 1
            } else {
                range.end - range.start - 1
            };
            let Some(last) = phys.checked_add(phys_span) else {
                result = Err(ERANGE);
                break;
            };
            if last >> self.oas != 0 {
                result = Err(ERANGE);
                break;
            }
            if self
                .ranges
                .iter()
                .any(|r| range.start < r.end && r.start < range.end)
            {
                result = Err(EBUSY);
                break;
            }
            if let Err(err) = self.ranges.push(range.clone(), GFP_KERNEL) {
                result = Err(err.into());
                break;
            }
            result = self.table.map_pages(range, phys, prot, single_page);
            if result.is_err() {
                break;
            }
            next = end;
        }
        if let Err(e) = result {
            let mut cleared = true;
            for range in &self.ranges[recorded..] {
                cleared &= self.table.unmap_pages(range.clone()).is_ok();
            }
            if cleared {
                self.ranges.truncate(recorded);
            } else {
                pr_err!("UserAddressSpace: mapping at {:#x} left in part\n", va);
            }
            return Err(e);
        }
        if resident {
            dma_mb(Full);
        }
        Ok(())
    }

    /// Withdraws whole mappings in `va`. Issues ASID-scoped TLBI for every active resident ASID.
    pub(crate) fn unmap_range(&mut self, va: Range<u64>, resident_asids: &[u8]) -> Result {
        if va.start >= va.end || self.overlaps_reserved_slot(&va) {
            return Err(EINVAL);
        }
        let inside = |r: &Range<u64>| va.start <= r.start && r.end <= va.end;
        let mut covered = 0;
        for r in self.ranges.iter() {
            if inside(r) {
                covered += r.end - r.start;
            } else if va.start < r.end && r.start < va.end {
                return Err(EINVAL);
            }
        }
        if covered != va.end - va.start {
            return Err(EINVAL);
        }
        for index in 0..self.ranges.len() {
            let range = self.ranges[index].clone();
            if inside(&range) {
                self.table.unmap_pages(range)?;
            }
        }
        for &asid in resident_asids {
            tlb::sync_context_unmap_range(asid, va.start, va.end, UAT_PGSZ as u64);
        }
        let mut kept = 0;
        for index in 0..self.ranges.len() {
            let range = self.ranges[index].clone();
            if !inside(&range) {
                self.ranges[kept] = range;
                kept += 1;
            }
        }
        self.ranges.truncate(kept);
        Ok(())
    }

    /// Retains the page tables until reboot when a session faults with live hardware references.
    pub(crate) fn retain(self) {
        core::mem::forget(self);
    }
}

impl Drop for UserAddressSpace {
    fn drop(&mut self) {
        for range in self.ranges.iter() {
            if self.table.unmap_pages(range.clone()).is_err() {
                pr_err!("UserAddressSpace::drop: failed to unmap {:#x?}\n", range);
            }
        }
        // Clear every borrowed L2 descriptor before `UatPageTable::drop()` frees owned tables.
        self.detach_render_l2();
        self.detach_compute_l2();
        for &slot_va in self.borrowed_l2.iter() {
            let _ = self.table.set_l2_descriptor(slot_va, 0);
        }
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        // Context 0 must stop naming the leaf table before the table is emptied and freed
        if let Some(shared) = &self.shared {
            let withdrawn = shared.parent.entry(shared.va, SLOT_SHIFT).map(|entry| {
                entry.compare_exchange(shared.descriptor, 0, Ordering::Relaxed, Ordering::Relaxed)
            });
            if !matches!(withdrawn, Ok(Ok(_))) {
                pr_err!(
                    "GpuContext::drop: context 0 entry for {:#x} was overwritten\n",
                    shared.va
                );
            }
        }
        if let (Some((ttb0, ttb1)), Ok(slots)) = (self.published, self.gptbat.slots()) {
            let bases = &slots[self.slot];
            for (base, ours) in [(&bases.ttb0, ttb0), (&bases.ttb1, ttb1)] {
                if base
                    .compare_exchange(ours, 0, Ordering::Relaxed, Ordering::Relaxed)
                    .is_err()
                {
                    pr_err!("GpuContext::drop: context {} was overwritten\n", self.slot);
                }
            }
        }
        for range in self.ranges.iter() {
            if self.table.unmap_pages(range.clone()).is_err() {
                pr_err!("GpuContext::drop: failed to unmap {:#x?}\n", range);
            }
        }
    }
}
