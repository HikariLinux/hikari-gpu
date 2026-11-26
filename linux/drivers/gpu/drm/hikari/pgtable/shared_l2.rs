// SPDX-License-Identifier: MIT

//! Firmware address window of G18, translated by a level-2 table the bootloader owns.
//!
//! The table is shared: firmware and the bootloader keep entries of their own in it. This module
//! claims empty entries inside one range of the window and gives each a leaf table it allocates.
//! Which leaf tables it owns is recorded here, never read back from the shared entries.

use core::ops::Range;
use core::sync::atomic::Ordering;

use kernel::{
    io::{
        memremap::{
            CacheType,
            MemRemap, //
        },
        PhysAddr, //
    },
    page::Page,
    prelude::*,
    sync::barrier::{
        dma_mb,
        ordering::Write, //
    }, //
};

use super::{
    clear,
    Prot,
    Pte,
    PTE_SIZE,
    PTE_TYPE_BITS,
    PTE_TYPE_LEAF_TABLE,
    UAT_HIGH_BITS_SHIFT,
    UAT_LVBIT,
    UAT_LVMSK,
    UAT_NPTE,
    UAT_PGBIT,
    UAT_PGMSK,
    UAT_PGSZ,
    UAT_PROT_BITS, //
};

/// Number of address bits one level-2 entry translates.
const SLOT_SHIFT: usize = UAT_PGBIT + UAT_LVBIT;
/// Size of the range one level-2 entry translates.
pub(crate) const SLOT_SIZE: u64 = 1 << SLOT_SHIFT;
/// Number of address bits one level-2 table translates.
const WINDOW_SHIFT: usize = SLOT_SHIFT + UAT_LVBIT;

/// Borrows the entries of a mapped level-2 table.
fn entries(l2: &MemRemap) -> Result<&[Pte; UAT_NPTE]> {
    // SAFETY: Any 64-bit value is a valid `Pte`, and by the safety requirements of
    // `SharedL2Table::new()` everything else that writes this page does so with single aligned
    // 64-bit writes.
    unsafe { l2.as_ref() }
}

pub(crate) struct SharedL2Table {
    l2: MemRemap,
    l2_phys: PhysAddr,
    va_range: Range<u64>,
    /// The leaf table of each level-2 entry under `va_range`, once claimed.
    tables: KVec<Option<Page>>,
    oas_mask: u64,
    revoked: bool,
}

impl SharedL2Table {
    /// Prepares to claim the entries of the level-2 table at `l2_phys` that translate `va_range`.
    ///
    /// Writes nothing. Fails with [`EBUSY`] if any of those entries is already in use.
    ///
    /// # Safety
    ///
    /// For as long as the returned table exists:
    ///
    /// - The page at `l2_phys` must be the level-2 table of the window containing `va_range`. It
    ///   must be memory that stays reserved, and every other CPU mapping of it must be
    ///   write-back cacheable.
    /// - Nothing else may write the entries that translate `va_range`. Other entries may only
    ///   change by single aligned 64-bit writes.
    ///
    /// The table must not be dropped while the firmware or the GPU can still translate through an
    /// entry it published: they must be stopped, or must have invalidated what they cached of
    /// `va_range` after [`Self::revoke()`].
    pub(crate) unsafe fn new(l2_phys: PhysAddr, va_range: Range<u64>, oas: u32) -> Result<Self> {
        if !(UAT_PGBIT as u32..=UAT_HIGH_BITS_SHIFT).contains(&oas) {
            return Err(EINVAL);
        }
        let last = va_range.end.checked_sub(1).ok_or(EINVAL)?;
        if l2_phys & (UAT_PGMSK as PhysAddr) != 0
            || va_range.start > last
            || (va_range.start | va_range.end) & (SLOT_SIZE - 1) != 0
            || (va_range.start ^ last) >> WINDOW_SHIFT != 0
        {
            return Err(EINVAL);
        }

        let first = ((va_range.start >> SLOT_SHIFT) & UAT_LVMSK) as usize;
        let count = ((va_range.end - va_range.start) >> SLOT_SHIFT) as usize;
        let mut tables = KVec::new();
        for _ in 0..count {
            tables.push(None, GFP_KERNEL)?;
        }

        // SAFETY: The caller keeps the page reserved and mapped write-back everywhere else.
        let l2 = unsafe { MemRemap::new(l2_phys, UAT_PGSZ, CacheType::WriteBack) }?;
        let busy = entries(&l2)?[first..first + count]
            .iter()
            .any(|pte| pte.load(Ordering::Relaxed) != 0);
        if busy {
            pr_err!(
                "SharedL2Table::new: L2 at {:#x} already maps part of {:#x?}\n",
                l2_phys,
                va_range
            );
            return Err(EBUSY);
        }

        Ok(Self {
            l2,
            l2_phys,
            va_range,
            tables,
            oas_mask: (1u64 << oas) - 1,
            revoked: false,
        })
    }

    pub(crate) fn l2_phys(&self) -> PhysAddr {
        self.l2_phys
    }

    /// Index in the level-2 table of the entry for `self.tables[index]`.
    fn slot(&self, index: usize) -> usize {
        ((self.va_range.start >> SLOT_SHIFT) & UAT_LVMSK) as usize + index
    }

    /// Index in `self.tables` of the leaf table translating `iova`, which is in `va_range`.
    fn index(&self, iova: u64) -> usize {
        ((iova - self.va_range.start) >> SLOT_SHIFT) as usize
    }

    fn check(&self, range: &Range<u64>) -> Result {
        if (range.start | range.end) & (UAT_PGMSK as u64) != 0
            || range.start > range.end
            || range.start < self.va_range.start
            || range.end > self.va_range.end
        {
            return Err(EINVAL);
        }
        Ok(())
    }

    /// Allocates the leaf table `index` and publishes it in its level-2 entry, unless done.
    fn claim(&mut self, index: usize) -> Result {
        if self.tables[index].is_some() {
            return Ok(());
        }
        let page = Page::alloc_page(GFP_KERNEL | __GFP_ZERO)?;
        let phys = page.phys();
        if phys & !self.oas_mask != 0 {
            pr_err!("SharedL2Table: leaf table at {:#x} is beyond the OAS\n", phys);
            return Err(ERANGE);
        }
        // A walker must not see the table before its zeroed entries
        dma_mb(Write);
        if let Err(theirs) = entries(&self.l2)?[self.slot(index)].compare_exchange(
            0,
            phys | PTE_TYPE_LEAF_TABLE,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            pr_err!(
                "SharedL2Table: L2 entry {} was taken ({:#x})\n",
                self.slot(index),
                theirs
            );
            return Err(EBUSY);
        }
        self.tables[index] = Some(page);
        Ok(())
    }

    /// Runs `f` on the leaf entries for `range`, one claimed leaf table at a time.
    fn with_leaves(
        &self,
        range: &Range<u64>,
        mut f: impl FnMut(u64, &[Pte]) -> Result,
    ) -> Result {
        let mut iova = range.start;
        while iova < range.end {
            let first = ((iova >> UAT_PGBIT) & UAT_LVMSK) as usize;
            let count = (((range.end - iova) >> UAT_PGBIT) as usize).min(UAT_NPTE - first);
            if let Some(table) = &self.tables[self.index(iova)] {
                table.with_pointer_into_page(first * PTE_SIZE, count * PTE_SIZE, |p| {
                    // SAFETY: The range was bounds checked and is `Pte` aligned within a page we
                    // own, which is only ever accessed as atomics.
                    f(iova, unsafe {
                        core::slice::from_raw_parts(p.cast::<Pte>(), count)
                    })
                })?;
            }
            iova += (count << UAT_PGBIT) as u64;
        }
        Ok(())
    }

    /// Maps `iova_range` to the memory at `phys`, or all of it to that one page if `one_page`.
    ///
    /// Fails with [`EBUSY`], before writing any leaf entry, if part of the range is mapped. Leaf
    /// tables claimed by a failed call stay claimed and empty.
    pub(crate) fn map_pages(
        &mut self,
        iova_range: Range<u64>,
        mut phys: PhysAddr,
        prot: Prot,
        one_page: bool,
    ) -> Result {
        self.check(&iova_range)?;
        if phys & (UAT_PGMSK as PhysAddr) != 0 {
            return Err(EINVAL);
        }
        if self.revoked {
            return Err(ENODEV);
        }
        if iova_range.is_empty() {
            return Ok(());
        }
        let len = if one_page {
            UAT_PGSZ as u64
        } else {
            iova_range.end - iova_range.start
        };
        if phys.checked_add(len - 1).ok_or(ERANGE)? & !self.oas_mask != 0 {
            return Err(ERANGE);
        }

        for index in self.index(iova_range.start)..=self.index(iova_range.end - 1) {
            self.claim(index)?;
        }
        self.with_leaves(&iova_range, |iova, ptes| {
            if ptes.iter().any(|pte| pte.load(Ordering::Relaxed) != 0) {
                pr_err!("SharedL2Table::map_pages: mapping exists near {:#x}\n", iova);
                return Err(EBUSY);
            }
            Ok(())
        })?;

        // The window belongs to the firmware address space, so its mappings are global
        let bits = prot.as_pte() | PTE_TYPE_LEAF_TABLE;
        self.with_leaves(&iova_range, |_, ptes| {
            for pte in ptes {
                pte.store(phys | bits, Ordering::Relaxed);
                if !one_page {
                    phys += UAT_PGSZ as PhysAddr;
                }
            }
            Ok(())
        })
    }

    pub(crate) fn reprot_pages(&mut self, iova_range: Range<u64>, prot: Prot) -> Result {
        self.check(&iova_range)?;
        self.with_leaves(&iova_range, |_, ptes| {
            for pte in ptes {
                let ptev = pte.load(Ordering::Relaxed);
                if ptev & PTE_TYPE_BITS == PTE_TYPE_LEAF_TABLE {
                    pte.store((ptev & !UAT_PROT_BITS) | prot.as_pte(), Ordering::Relaxed);
                }
            }
            Ok(())
        })
    }

    /// Clears the leaf entries for `iova_range`. Leaf tables stay claimed until drop.
    pub(crate) fn unmap_pages(&mut self, iova_range: Range<u64>) -> Result {
        self.check(&iova_range)?;
        self.with_leaves(&iova_range, |_, ptes| {
            clear(ptes);
            Ok(())
        })
    }

    /// Clears owned leaf entries and withdraws the level-2 entries this table published.
    /// The caller must still invalidate cached translations before freeing mapped memory.
    ///
    /// The leaf tables stay allocated until drop, and nothing can be mapped afterwards. Fails
    /// with [`EIO`] if a published entry no longer holds what was published; that entry is left
    /// as found.
    pub(crate) fn revoke(&mut self) -> Result {
        self.revoked = true;
        let leaves = self.with_leaves(&self.va_range, |_, ptes| {
            clear(ptes);
            Ok(())
        });
        leaves.and(self.unpublish())
    }

    fn unpublish(&self) -> Result {
        let l2 = entries(&self.l2)?;
        let mut result = Ok(());
        for (index, table) in self.tables.iter().enumerate() {
            let Some(table) = table else { continue };
            let slot = self.slot(index);
            match l2[slot].compare_exchange(
                table.phys() | PTE_TYPE_LEAF_TABLE,
                0,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) | Err(0) => {}
                Err(theirs) => {
                    pr_err!(
                        "SharedL2Table: L2 entry {} was overwritten ({:#x})\n",
                        slot,
                        theirs
                    );
                    result = Err(EIO);
                }
            }
        }
        result
    }
}

impl Drop for SharedL2Table {
    fn drop(&mut self) {
        if self.revoke().is_err() {
            pr_err!("SharedL2Table::drop: failed to revoke {:#x?}\n", self.va_range);
        }
    }
}
