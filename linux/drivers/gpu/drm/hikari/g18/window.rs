// SPDX-License-Identifier: MIT

//! The part of the firmware address window that the host fills.
//!
//! Every page is in one of three states, and the handle types say which:
//!
//! - [`PrivatePage`]: allocated and not mapped. Only the host can reach it, so it can be written.
//! - [`HostPage`], mapped: the firmware may read and write it at any time. The host only reads
//!   or writes protocol-owned single words.
//! - [`HostPage`], withdrawn: its entry is cleared, but a coprocessor may still translate
//!   through a cached copy of it. It is treated like a mapped page, forever.
//!
//! No page is freed before the window is dropped, which needs the GPU cluster to be off.
//!
//! Every handle names the window that made it. A window refuses the handles of another one,
//! including one that was dropped or whose memory it now occupies.

use core::ops::Range;
use core::sync::atomic::{
    AtomicU32,
    AtomicU64,
    Ordering, //
};

use kernel::{
    io::PhysAddr,
    page::Page,
    prelude::*,
    sync::barrier::{
        dma_mb,
        Full, //
    }, //
};

use crate::pgtable::{
    Prot,
    SharedL2Table,
    UAT_PGSZ, //
};

/// Identifies one [`HostWindow`] among all that ever existed.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct WindowId(u64);

impl WindowId {
    fn new() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            value.checked_add(1)
        })
        .map(Self)
        .map_err(|_| ENOMEM)
    }
}

/// A page of a [`HostWindow`] that only the host can reach.
#[derive(Debug)]
pub(crate) struct PrivatePage {
    owner: WindowId,
    index: usize,
}

/// A page of a [`HostWindow`] that is or was mapped for the firmware.
#[derive(Debug, Copy, Clone)]
pub(crate) struct HostPage {
    owner: WindowId,
    index: usize,
    va: u64,
}

impl HostPage {
    /// Address at which the firmware sees or saw the page.
    pub(crate) fn va(self) -> u64 {
        self.va
    }
}

/// An address of a [`HostWindow`] whose page was withdrawn and that nothing is mapped at.
#[derive(Debug)]
pub(crate) struct Vacated {
    owner: WindowId,
    va: u64,
}

impl Vacated {
    pub(crate) fn va(&self) -> u64 {
        self.va
    }
}

struct Slot {
    page: Page,
    /// Address the page is mapped at, if it is.
    mapped: Option<u64>,
    /// Whether the page was ever mapped. Such a page cannot be initialized again.
    published: bool,
}

pub(crate) struct HostWindow {
    id: WindowId,
    // Dropped first: it withdraws every table entry before the pages they name are freed.
    table: SharedL2Table,
    pages: KVec<Slot>,
    next: u64,
    end: u64,
    sealed: bool,
}

impl HostWindow {
    /// Claims `range` of the firmware address window translated by the table at `l2_phys`.
    ///
    /// # Safety
    ///
    /// The requirements of [`SharedL2Table::new()`] hold for `l2_phys` and `range`, and:
    ///
    /// - The GPU cluster is off, and stays off until [`Self::seal()`].
    /// - Once the cluster was powered on, the window is dropped only after the cluster is off
    ///   again. Otherwise it is given to [`Self::retain()`].
    pub(crate) unsafe fn new(l2_phys: PhysAddr, range: Range<u64>, oas: u32) -> Result<Self> {
        let (next, end) = (range.start, range.end);
        Ok(Self {
            id: WindowId::new()?,
            // SAFETY: By the safety requirements of this function.
            table: unsafe { SharedL2Table::new(l2_phys, range, oas) }?,
            pages: KVec::new(),
            next,
            end,
            sealed: false,
        })
    }

    /// Returns the slot that a handle of `owner` with `index` names, if this window made it.
    fn slot(&self, owner: WindowId, index: usize) -> Result<&Slot> {
        if owner != self.id {
            return Err(EINVAL);
        }
        self.pages.get(index).ok_or(EINVAL)
    }

    /// Returns the slot of a page that was never mapped.
    fn private_slot(&self, page: &PrivatePage) -> Result<&Slot> {
        let slot = self.slot(page.owner, page.index)?;
        if slot.published {
            return Err(EBUSY);
        }
        Ok(slot)
    }

    /// Allocates a zeroed page that is not mapped.
    pub(crate) fn alloc_page(&mut self) -> Result<PrivatePage> {
        let page = Page::alloc_page(GFP_KERNEL | __GFP_ZERO)?;
        let index = self.pages.len();
        let slot = Slot {
            page,
            mapped: None,
            published: false,
        };
        self.pages.push(slot, GFP_KERNEL)?;
        Ok(PrivatePage {
            owner: self.id,
            index,
        })
    }

    /// Copies `data` into a page that is not mapped.
    pub(crate) fn write(&mut self, page: &PrivatePage, offset: usize, data: &[u8]) -> Result {
        let slot = self.private_slot(page)?;
        slot.page.with_pointer_into_page(offset, data.len(), |dst| {
            // SAFETY: `dst` is valid for `data.len()` bytes. The slot belongs to this
            // window and was never mapped, so only this exclusive borrow reaches the page.
            unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len()) };
            Ok(())
        })
    }

    fn map(&mut self, page: PrivatePage, va: u64, prot: Prot) -> Result<HostPage> {
        let phys = self.private_slot(&page)?.page.phys();
        self.table
            .map_pages(va..va + UAT_PGSZ as u64, phys, prot, false)?;
        // A walker must see the entry before anything that tells it to use the address
        dma_mb(Full);
        let slot = &mut self.pages[page.index];
        slot.mapped = Some(va);
        slot.published = true;
        Ok(HostPage {
            owner: self.id,
            index: page.index,
            va,
        })
    }

    /// Address that [`Self::map_next()`] will use.
    pub(crate) fn next_va(&self) -> u64 {
        self.next
    }

    /// Address just past the last one [`Self::map_next()`] can use.
    pub(crate) fn end_va(&self) -> u64 {
        self.end
    }

    /// Maps `page` at the next free address of the window, before the cluster is powered on.
    ///
    /// On failure the page stays allocated and unmapped.
    pub(crate) fn map_next(&mut self, page: PrivatePage, prot: Prot) -> Result<HostPage> {
        if self.sealed {
            return Err(EBUSY);
        }
        self.map_at_next(page, prot)
    }

    fn map_at_next(&mut self, page: PrivatePage, prot: Prot) -> Result<HostPage> {
        let va = self.next;
        let end = va.checked_add(UAT_PGSZ as u64).ok_or(ENOMEM)?;
        if end > self.end {
            return Err(ENOMEM);
        }
        let mapped = self.map(page, va, prot)?;
        self.next = end;
        Ok(mapped)
    }

    /// Maps `page` at the next free address of the window while the firmware runs.
    ///
    /// The firmware translates the address once the entry is written; nothing it could have
    /// cached is replaced. On failure the page stays allocated and unmapped.
    pub(crate) fn map_next_live(&mut self, page: PrivatePage, prot: Prot) -> Result<HostPage> {
        if !self.sealed {
            return Err(EINVAL);
        }
        self.map_at_next(page, prot)
    }

    /// Clears the entry of a mapped page. The page stays allocated and is never written again.
    ///
    /// The coprocessors may keep using the page through cached translations until the caller
    /// invalidates them.
    pub(crate) fn withdraw(&mut self, page: HostPage) -> Result<Vacated> {
        if self.slot(page.owner, page.index)?.mapped != Some(page.va) {
            return Err(EINVAL);
        }
        self.table.unmap_pages(page.va..page.va + UAT_PGSZ as u64)?;
        self.pages[page.index].mapped = None;
        Ok(Vacated {
            owner: self.id,
            va: page.va,
        })
    }

    /// Maps `page` at an address whose previous page was withdrawn.
    ///
    /// A coprocessor uses the new page only once it no longer caches a translation of the
    /// address; until the caller invalidated that, it may keep using the withdrawn page.
    ///
    /// Fails with [`EBUSY`], with the page left allocated and unmapped, if the address is mapped.
    pub(crate) fn map_at(
        &mut self,
        page: PrivatePage,
        at: Vacated,
        prot: Prot,
    ) -> Result<HostPage> {
        if at.owner != self.id {
            return Err(EINVAL);
        }
        self.map(page, at.va, prot)
    }

    /// Physical backing of a mapped or withdrawn page.
    pub(crate) fn physical(&self, page: HostPage) -> Result<PhysAddr> {
        Ok(self.slot(page.owner, page.index)?.page.phys())
    }

    /// Reads a word of a mapped or withdrawn page, which the firmware may be writing.
    pub(crate) fn read32(&self, page: HostPage, offset: usize) -> Result<u32> {
        if offset % 4 != 0 {
            return Err(EINVAL);
        }
        let slot = self.slot(page.owner, page.index)?;
        slot.page.with_pointer_into_page(offset, 4, |p| {
            // SAFETY: `p` is valid and aligned for a `u32` in a page this window owns. Once a
            // page was mapped the host accesses it only here, and the firmware stores whole
            // words.
            Ok(unsafe { &*p.cast::<AtomicU32>() }.load(Ordering::Relaxed))
        })
    }

    /// Stores a word of a mapped page that the firmware's protocol leaves to the host to write.
    ///
    /// The store is a single aligned word, like the firmware's own. Nothing here knows the
    /// protocol: the caller must own the word.
    pub(crate) fn store32(&self, page: HostPage, offset: usize, value: u32) -> Result {
        if offset % 4 != 0 {
            return Err(EINVAL);
        }
        let slot = self.slot(page.owner, page.index)?;
        if slot.mapped != Some(page.va) {
            return Err(EINVAL);
        }
        slot.page.with_pointer_into_page(offset, 4, |p| {
            // SAFETY: `p` is valid and aligned for a `u32` in a page this window owns, which is
            // only accessed as atomic words once it was mapped.
            unsafe { &*p.cast::<AtomicU32>() }.store(value, Ordering::Relaxed);
            Ok(())
        })
    }

    /// Ends the phase before the GPU cluster is powered on. Afterwards pages take new addresses
    /// only through [`Self::map_next_live()`].
    pub(crate) fn seal(&mut self) {
        self.sealed = true;
    }

    /// Keeps every table and page of the window allocated and mapped until reboot, for
    /// coprocessors that may still run.
    pub(crate) fn retain(self) {
        core::mem::forget(self);
    }
}
