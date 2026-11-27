// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! UAT Page Table management
//!
//! AGX GPUs use an MMU called the UAT, which is largely compatible with the ARM64 page table
//! format. This module manages the actual page tables by allocating raw memory pages from
//! the kernel page allocator.

use core::fmt::Debug;
use core::mem::{
    size_of,
    ManuallyDrop, //
};
use core::ops::Range;
#[cfg(CONFIG_DEV_COREDUMP)]
use core::ptr;
use core::sync::atomic::{
    AtomicU64,
    Ordering, //
};

#[cfg(CONFIG_DEV_COREDUMP)]
use kernel::io::{
    IoCopyable,
    SysMem,
    SysMemBackend, //
};
#[cfg(CONFIG_DEV_COREDUMP)]
use kernel::uapi::{
    PF_R,
    PF_W,
    PF_X, //
};
use kernel::{
    error::Result,
    io::PhysAddr,
    page::{
        BorrowedPage,
        Page,
        PAGE_SIZE, //
    },
    prelude::*,
    sync::barrier::{
        dma_mb,
        ordering::Write, //
    }, //
};

use crate::debug::*;
use crate::util::align;

mod ias;
mod shared_l2;

pub(crate) use ias::InputWidth;
pub(crate) use shared_l2::SharedL2Table;

const DEBUG_CLASS: DebugFlags = DebugFlags::PgTable;

/// Number of bits in a page offset.
pub(crate) const UAT_PGBIT: usize = 14;
/// UAT page size.
pub(crate) const UAT_PGSZ: usize = 1 << UAT_PGBIT;
/// UAT page offset mask.
pub(crate) const UAT_PGMSK: usize = UAT_PGSZ - 1;

// Each table is one order-0 page, and a dumped UAT page is copied into one page.
static_assert!(
    PAGE_SIZE == UAT_PGSZ,
    "UAT page tables require 16K kernel pages"
);

type Pte = AtomicU64;

const PTE_BIT: usize = 3; // log2(sizeof(Pte))
const PTE_SIZE: usize = 1 << PTE_BIT;

/// Number of PTEs per page.
const UAT_NPTE: usize = UAT_PGSZ / size_of::<Pte>();

/// Number of address bits to address a level
const UAT_LVBIT: usize = UAT_PGBIT - PTE_BIT;
/// Number of entries per level
const UAT_LVSZ: usize = UAT_NPTE;
/// Mask of level bits
const UAT_LVMSK: u64 = (UAT_LVSZ - 1) as u64;

const UAT_LEVELS: usize = 3;

/// Input address width used by the existing G13/G14 backends.
pub(crate) const UAT_IAS: usize = InputWidth::LEGACY.bits() as usize;

static_assert!(ias::ROOT_SHIFT as usize == UAT_PGBIT + (UAT_LEVELS - 1) * UAT_LVBIT);

const PTE_TYPE_BITS: u64 = 3;
const PTE_TYPE_LEAF_TABLE: u64 = 3;

const UAT_NON_GLOBAL: u64 = 1 << 11;
const UAT_AP_SHIFT: u32 = 6;
const UAT_AP_BITS: u64 = 3 << UAT_AP_SHIFT;
const UAT_HIGH_BITS_SHIFT: u32 = 52;
const UAT_HIGH_BITS: u64 = 0xfff << UAT_HIGH_BITS_SHIFT;
const UAT_MEMATTR_SHIFT: u32 = 2;
const UAT_MEMATTR_BITS: u64 = 7 << UAT_MEMATTR_SHIFT;

const UAT_PROT_BITS: u64 = UAT_AP_BITS | UAT_MEMATTR_BITS | UAT_HIGH_BITS;

const UAT_AF: u64 = 1 << 10;

const MEMATTR_CACHED: u8 = 0;
const MEMATTR_DEV: u8 = 1;
const MEMATTR_UNCACHED: u8 = 2;

const AP_FW_GPU: u8 = 0;
const AP_FW: u8 = 1;
const AP_GPU: u8 = 2;

const HIGH_BITS_PXN: u16 = 1 << 1;
const HIGH_BITS_UXN: u16 = 1 << 2;
const HIGH_BITS_GPU_ACCESS: u16 = 1 << 3;

#[cfg(CONFIG_DEV_COREDUMP)]
pub(crate) const PTE_ADDR_BITS: u64 = (!UAT_PGMSK as u64) & (!UAT_HIGH_BITS);

#[derive(Debug, Copy, Clone)]
pub(crate) struct Prot {
    memattr: u8,
    ap: u8,
    high_bits: u16,
}

// Firmware + GPU access
const PROT_FW_GPU_NA: Prot = Prot::from_bits(AP_FW_GPU, 0, 0);
const _PROT_FW_GPU_RO: Prot = Prot::from_bits(AP_FW_GPU, 0, 1);
const _PROT_FW_GPU_WO: Prot = Prot::from_bits(AP_FW_GPU, 1, 0);
const PROT_FW_GPU_RW: Prot = Prot::from_bits(AP_FW_GPU, 1, 1);

// Firmware only access
const PROT_FW_RO: Prot = Prot::from_bits(AP_FW, 0, 0);
const _PROT_FW_NA: Prot = Prot::from_bits(AP_FW, 0, 1);
const PROT_FW_RW: Prot = Prot::from_bits(AP_FW, 1, 0);
const PROT_FW_RW_GPU_RO: Prot = Prot::from_bits(AP_FW, 1, 1);

// GPU only access
const PROT_GPU_RO: Prot = Prot::from_bits(AP_GPU, 0, 0);
const PROT_GPU_WO: Prot = Prot::from_bits(AP_GPU, 0, 1);
const PROT_GPU_RW: Prot = Prot::from_bits(AP_GPU, 1, 0);
const _PROT_GPU_NA: Prot = Prot::from_bits(AP_GPU, 1, 1);

#[cfg(CONFIG_DEV_COREDUMP)]
const PF_RW: u32 = PF_R | PF_W;
#[cfg(CONFIG_DEV_COREDUMP)]
const PF_RX: u32 = PF_R | PF_X;

// For crash dumps
#[cfg(CONFIG_DEV_COREDUMP)]
const PROT_TO_PERMS_FW: [[u32; 4]; 4] = [
    [0, 0, 0, PF_RW],
    [0, PF_RW, 0, PF_RW],
    [PF_RX, PF_RX, 0, PF_R],
    [PF_RX, PF_RW, 0, PF_R],
];
#[cfg(CONFIG_DEV_COREDUMP)]
const PROT_TO_PERMS_OS: [[u32; 4]; 4] = [
    [0, PF_R, PF_W, PF_RW],
    [PF_R, 0, PF_RW, PF_RW],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
];

pub(crate) mod prot {
    pub(crate) use super::Prot;
    use super::*;

    /// Firmware MMIO R/W
    pub(crate) const PROT_FW_MMIO_RW: Prot = PROT_FW_RW.memattr(MEMATTR_DEV);
    /// Firmware MMIO R/O
    pub(crate) const PROT_FW_MMIO_RO: Prot = PROT_FW_RO.memattr(MEMATTR_DEV);
    /// Firmware shared (uncached) RW
    pub(crate) const PROT_FW_SHARED_RW: Prot = PROT_FW_RW.memattr(MEMATTR_UNCACHED);
    /// Firmware shared (uncached) RO
    pub(crate) const PROT_FW_SHARED_RO: Prot = PROT_FW_RO.memattr(MEMATTR_UNCACHED);
    /// Firmware private (cached) RW
    pub(crate) const PROT_FW_PRIV_RW: Prot = PROT_FW_RW.memattr(MEMATTR_CACHED);
    /// Firmware/GPU shared (uncached) RW
    pub(crate) const PROT_GPU_FW_SHARED_RW: Prot = PROT_FW_GPU_RW.memattr(MEMATTR_UNCACHED);
    /// Firmware/GPU shared (private) RW
    pub(crate) const PROT_GPU_FW_PRIV_RW: Prot = PROT_FW_GPU_RW.memattr(MEMATTR_CACHED);
    /// Firmware-RW/GPU-RO shared (private) RW
    pub(crate) const PROT_GPU_RO_FW_PRIV_RW: Prot = PROT_FW_RW_GPU_RO.memattr(MEMATTR_CACHED);
    /// Firmware-RW/GPU-RO shared (uncached), as the G18 bootloader maps firmware objects
    pub(crate) const PROT_GPU_RO_FW_SHARED_RW: Prot = PROT_FW_RW_GPU_RO.memattr(MEMATTR_UNCACHED);
    /// GPU shared/coherent RW
    pub(crate) const PROT_GPU_SHARED_RW: Prot = PROT_GPU_RW.memattr(MEMATTR_UNCACHED);
    /// GPU shared/coherent RO
    pub(crate) const PROT_GPU_SHARED_RO: Prot = PROT_GPU_RO.memattr(MEMATTR_UNCACHED);
    /// GPU shared/coherent WO
    pub(crate) const PROT_GPU_SHARED_WO: Prot = PROT_GPU_WO.memattr(MEMATTR_UNCACHED);
}

impl Prot {
    const fn from_bits(ap: u8, uxn: u16, pxn: u16) -> Self {
        assert!(uxn <= 1);
        assert!(pxn <= 1);
        assert!(ap <= 3);

        Prot {
            high_bits: HIGH_BITS_GPU_ACCESS | (pxn * HIGH_BITS_PXN) | (uxn * HIGH_BITS_UXN),
            memattr: 0,
            ap,
        }
    }

    #[cfg(CONFIG_DEV_COREDUMP)]
    pub(crate) const fn from_pte(pte: u64) -> Self {
        Prot {
            high_bits: (pte >> UAT_HIGH_BITS_SHIFT) as u16,
            ap: ((pte & UAT_AP_BITS) >> UAT_AP_SHIFT) as u8,
            memattr: ((pte & UAT_MEMATTR_BITS) >> UAT_MEMATTR_SHIFT) as u8,
        }
    }

    #[cfg(CONFIG_DEV_COREDUMP)]
    pub(crate) const fn elf_flags(&self) -> u32 {
        let ap = (self.ap & 3) as usize;
        let uxn = if self.high_bits & HIGH_BITS_UXN != 0 {
            1
        } else {
            0
        };
        let pxn = if self.high_bits & HIGH_BITS_PXN != 0 {
            1
        } else {
            0
        };
        let gpu = self.high_bits & HIGH_BITS_GPU_ACCESS != 0;

        // Format:
        // [12 top bits of PTE] [12 bottom bits of PTE] [5 bits pad] [ELF RWX]
        let mut perms = if gpu {
            PROT_TO_PERMS_OS[ap][(uxn << 1) | pxn]
        } else {
            PROT_TO_PERMS_FW[ap][(uxn << 1) | pxn]
        };

        perms |= ((self.as_pte() >> 52) << 20) as u32;
        perms |= ((self.as_pte() & 0xfff) << 8) as u32;

        perms
    }

    const fn memattr(&self, memattr: u8) -> Self {
        Self { memattr, ..*self }
    }

    const fn as_pte(&self) -> u64 {
        (self.ap as u64) << UAT_AP_SHIFT
            | (self.high_bits as u64) << UAT_HIGH_BITS_SHIFT
            | (self.memattr as u64) << UAT_MEMATTR_SHIFT
            | UAT_AF
    }

    pub(crate) const fn is_cached_noncoherent(&self) -> bool {
        self.ap != AP_GPU && self.memattr == MEMATTR_CACHED
    }

    pub(crate) const fn as_uncached(&self) -> Self {
        self.memattr(MEMATTR_UNCACHED)
    }
}

impl Default for Prot {
    fn default() -> Self {
        PROT_FW_GPU_NA
    }
}

#[cfg(CONFIG_DEV_COREDUMP)]
pub(crate) struct DumpedPage {
    pub(crate) iova: u64,
    pub(crate) pte: u64,
    pub(crate) data: Option<Page>,
}

pub(crate) struct UatPageTable {
    ttb: PhysAddr,
    /// The TTB page if we allocated it, or `None` for a firmware-owned TTB.
    ttb_page: Option<Page>,
    va_range: Range<u64>,
    ias: InputWidth,
    oas_mask: u64,
}

/// Runs `f` on the entries of the top-level table `ttb` that translate `va_range`.
fn with_ttb_entries<T>(
    ttb: &Page,
    ias: InputWidth,
    va_range: &Range<u64>,
    f: impl FnOnce(&[Pte]) -> T,
) -> Result<T> {
    let entries = ias.root_entries(va_range).ok_or(EINVAL)?;
    let (first, count) = (entries.start, entries.len());

    ttb.with_pointer_into_page(first * PTE_SIZE, count * PTE_SIZE, |p| {
        // SAFETY: The range was bounds checked and is `Pte` aligned within the page.
        Ok(f(unsafe {
            core::slice::from_raw_parts(p.cast::<Pte>(), count)
        }))
    })
}

fn clear(ptes: &[Pte]) {
    ptes.iter().for_each(|pte| pte.store(0, Ordering::Relaxed));
}

/// Like [`UatPageTable::revoke()`], for the table that [`UatPageTable::new()`] created with TTB
/// `ttb`, input address width `ias` and output address size `oas`.
///
/// # Safety
///
/// That table must not be dropped during this call.
pub(crate) unsafe fn revoke_user(ttb: PhysAddr, ias: InputWidth, oas: u32) -> Result {
    // Dropping this view would free the tables it borrows.
    let mut view = ManuallyDrop::new(UatPageTable {
        ttb,
        ttb_page: None,
        va_range: 0..ias.size(),
        ias,
        oas_mask: (1u64 << oas) - 1,
    });
    view.revoke()
}

impl UatPageTable {
    pub(crate) fn new(ias: InputWidth, oas: u32) -> Result<Self> {
        mod_pr_debug!("UATPageTable::new: ias={} oas={}\n", ias.bits(), oas);
        let ttb_page = Page::alloc_page(GFP_KERNEL | __GFP_ZERO)?;
        Ok(UatPageTable {
            ttb: ttb_page.phys(),
            ttb_page: Some(ttb_page),
            va_range: 0..ias.size(),
            ias,
            oas_mask: (1u64 << oas) - 1,
        })
    }

    /// Takes over the entries of the firmware top-level table `ttb` that cover `va_range`.
    ///
    /// # Safety
    ///
    /// While the returned table exists:
    /// - the page at `ttb` must not be freed, reused, hot-removed, or removed from the kernel
    ///   direct map;
    /// - nothing else may write the root entries covering `va_range` or the tables below them;
    /// - tables reachable from `ttb` outside `va_range` that are System RAM must not be freed,
    ///   hot-removed, or removed from the kernel direct map.
    pub(crate) unsafe fn new_with_ttb(
        ttb: PhysAddr,
        va_range: Range<u64>,
        ias: InputWidth,
        oas: u32,
    ) -> Result<Self> {
        mod_pr_debug!(
            "UATPageTable::new_with_ttb: ttb={:#x} range={:#x?} ias={} oas={}\n",
            ttb,
            va_range,
            ias.bits(),
            oas
        );
        if ttb & (UAT_PGMSK as PhysAddr) != 0 {
            return Err(EINVAL);
        }
        // Drop frees and clears whole root entries, so `va_range` must cover whole entries.
        let entry_mask = (1u64 << ias::ROOT_SHIFT) - 1;
        if ias.local(&va_range).is_none() || (va_range.start | va_range.end) & entry_mask != 0 {
            return Err(EINVAL);
        }
        // SAFETY: The caller keeps the TTB page allocated and mapped while we exist.
        let Some(ttb_page) = (unsafe { BorrowedPage::from_phys(ttb) }) else {
            pr_err!(
                "UATPageTable::new_with_ttb: ttb at {:#x} is not mapped (DT using no-map?)\n",
                ttb
            );
            return Err(EIO);
        };
        // Drop frees every table under `va_range`, so none of them may predate us.
        let empty = with_ttb_entries(&ttb_page, ias, &va_range, |ptes| {
            ptes.iter().all(|pte| pte.load(Ordering::Relaxed) == 0)
        })?;
        if !empty {
            pr_err!(
                "UATPageTable::new_with_ttb: ttb at {:#x} already maps {:#x?}\n",
                ttb,
                va_range
            );
            return Err(EBUSY);
        }

        Ok(UatPageTable {
            ttb,
            ttb_page: None,
            va_range,
            ias,
            oas_mask: (1u64 << oas) - 1,
        })
    }

    pub(crate) fn ttb(&self) -> PhysAddr {
        self.ttb
    }

    /// Clears every leaf entry, then the root entries this table owns, so that no walk through
    /// its TTB reaches a mapping, even one that already passed the root. The tables below stay
    /// allocated, and later unmaps skip them.
    pub(crate) fn revoke(&mut self) -> Result {
        let leaves = self.with_pages(self.va_range.clone(), false, false, |_, ptes| {
            clear(ptes);
            Ok(())
        });
        leaves.and(self.clear_root())
    }

    fn clear_root(&self) -> Result {
        match &self.ttb_page {
            Some(ttb) => with_ttb_entries(ttb, self.ias, &self.va_range, clear),
            None => {
                // SAFETY: `new_with_ttb()` checked the TTB, and its caller keeps it alive while we
                // exist. For a `revoke_user()` view, its caller keeps the TTB page alive.
                let ttb = unsafe { BorrowedPage::from_phys_unchecked(self.ttb) };
                with_ttb_entries(&ttb, self.ias, &self.va_range, clear)
            }
        }
    }

    /// Borrows the page table at `phys` for one walk step.
    ///
    /// # Safety
    ///
    /// `phys` must be `self.ttb` or come from a table descriptor reachable from it, and if
    /// `foreign` is false, it must also lie under `va_range`. The borrow must end before
    /// `with_pages()` frees that table.
    unsafe fn table(&self, phys: PhysAddr, foreign: bool) -> Result<BorrowedPage<'_>> {
        if foreign {
            // SAFETY: The caller of `new_with_ttb()` keeps firmware tables alive, ours are only
            // freed on drop, and our caller bounds the borrow.
            unsafe { BorrowedPage::from_phys(phys) }.ok_or(EIO)
        } else {
            // SAFETY: `new_with_ttb()` checked a firmware TTB, and every table under `va_range`
            // came from `Page::into_phys()`. The caller bounds the borrow.
            Ok(unsafe { BorrowedPage::from_phys_unchecked(phys) })
        }
    }

    fn with_pages<F>(
        &mut self,
        iova_range: Range<u64>,
        alloc: bool,
        free: bool,
        mut cb: F,
    ) -> Result
    where
        F: FnMut(u64, &[Pte]) -> Result,
    {
        mod_pr_debug!(
            "UATPageTable::with_pages: {:#x?} alloc={} free={}\n",
            iova_range,
            alloc,
            free
        );
        if (iova_range.start | iova_range.end) & (UAT_PGMSK as u64) != 0 {
            pr_err!(
                "UATPageTable::with_pages: iova range not aligned: {:#x?}\n",
                iova_range
            );
            return Err(EINVAL);
        }

        if iova_range.is_empty() {
            return Ok(());
        }

        // Only tables under `va_range` are ours to allocate, free, or borrow unchecked.
        let foreign = iova_range.start < self.va_range.start || iova_range.end > self.va_range.end;
        if foreign && (alloc || free) {
            pr_err!(
                "UATPageTable::with_pages: {:#x?} is outside {:#x?}\n",
                iova_range,
                self.va_range
            );
            return Err(EINVAL);
        }

        // A range outside one translation half would alias other addresses of this table.
        let Some(local) = self.ias.local(&iova_range) else {
            pr_err!(
                "UATPageTable::with_pages: {:#x?} does not fit {} address bits\n",
                iova_range,
                self.ias.bits()
            );
            return Err(EINVAL);
        };
        let mut iova = local.start;
        let mut last_iova = iova;
        let end = local.end;

        let mut pt_addr: [Option<PhysAddr>; UAT_LEVELS] = Default::default();
        pt_addr[UAT_LEVELS - 1] = Some(self.ttb);

        'outer: while iova < end {
            mod_pr_debug!("UATPageTable::with_pages: iova={:#x}\n", iova);
            let addr_diff = last_iova ^ iova;
            for level in (0..UAT_LEVELS - 1).rev() {
                // If the iova has changed at this level or above, invalidate the physaddr
                if addr_diff & !((1 << (UAT_PGBIT + (level + 1) * UAT_LVBIT)) - 1) != 0 {
                    if let Some(phys) = pt_addr[level].take() {
                        if free {
                            mod_pr_debug!(
                                "UATPageTable::with_pages: free level {} {:#x?}\n",
                                level,
                                phys
                            );
                            // SAFETY: Tables under `va_range` came from `Page::into_phys()`, and
                            // each is reachable from one descriptor, so this walk frees it once.
                            drop(unsafe { Page::from_phys(phys) });
                        }
                        mod_pr_debug!("UATPageTable::with_pages: invalidate level {}\n", level);
                    }
                }
            }
            last_iova = iova;
            for level in (0..UAT_LEVELS - 1).rev() {
                // Fetch the page table base address for this level
                if pt_addr[level].is_none() {
                    let phys = pt_addr[level + 1].unwrap();
                    mod_pr_debug!(
                        "UATPageTable::with_pages: need level {}, parent phys {:#x}\n",
                        level,
                        phys
                    );
                    let upidx = ((iova >> (UAT_PGBIT + (level + 1) * UAT_LVBIT) as u64) & UAT_LVMSK)
                        as usize;
                    // SAFETY: `phys` is the TTB or was read from a descriptor, and the borrow ends
                    // before this walk frees any table.
                    let upt = unsafe { self.table(phys, foreign) }?;
                    mod_pr_debug!("UATPageTable::with_pages: borrowed phys {:#x}\n", phys);
                    pt_addr[level] =
                        upt.with_pointer_into_page(upidx * PTE_SIZE, PTE_SIZE, |p| {
                            let uptep = p as *const _ as *const Pte;
                            // SAFETY: with_pointer_into_page() ensures the pointer is valid,
                            // and our index is aligned so it is safe to deref as an AtomicU64.
                            let upte = unsafe { &*uptep };
                            let mut upte_val = upte.load(Ordering::Relaxed);
                            // Allocate if requested
                            if upte_val == 0 && alloc {
                                let pt_page = Page::alloc_page(GFP_KERNEL | __GFP_ZERO)?;
                                let pt_paddr = pt_page.phys();
                                mod_pr_debug!(
                                    "UATPageTable::with_pages: alloc PT at {:#x}\n",
                                    pt_paddr
                                );
                                // The descriptor is the only record of ownership, so the address
                                // must survive the OAS mask applied when reading it back.
                                if pt_paddr & !self.oas_mask != 0 {
                                    pr_err!(
                                        "UATPageTable::with_pages: PT at {:#x} is beyond the OAS\n",
                                        pt_paddr
                                    );
                                    return Err(ERANGE);
                                }
                                upte_val = pt_page.into_phys() | PTE_TYPE_LEAF_TABLE;
                                // A walker must not see the table before its zeroed entries
                                dma_mb(Write);
                                upte.store(upte_val, Ordering::Relaxed);
                            }
                            if upte_val & PTE_TYPE_BITS == PTE_TYPE_LEAF_TABLE {
                                Ok(Some(upte_val & self.oas_mask & (!UAT_PGMSK as u64)))
                            } else if upte_val == 0 || (!alloc && !free) {
                                mod_pr_debug!("UATPageTable::with_pages: no level {}\n", level);
                                Ok(None)
                            } else {
                                pr_err!("UATPageTable::with_pages: Unexpected Table PTE value {:#x} at iova {:#x} index {} phys {:#x}\n", upte_val,
                                        iova, level + 1, phys + ((upidx * PTE_SIZE) as PhysAddr));
                                Ok(None)
                            }
                        })?;
                    mod_pr_debug!(
                        "UATPageTable::with_pages: level {} PT {:#x?}\n",
                        level,
                        pt_addr[level]
                    );
                }
                // If we don't have a page table, skip this entire level
                if pt_addr[level].is_none() {
                    let block = 1 << (UAT_PGBIT + UAT_LVBIT * (level + 1));
                    let old = iova;
                    iova = align(iova + 1, block);
                    mod_pr_debug!(
                        "UATPageTable::with_pages: skip {:#x} {:#x} -> {:#x}\n",
                        block,
                        old,
                        iova
                    );
                    continue 'outer;
                }
            }

            let idx = ((iova >> UAT_PGBIT as u64) & UAT_LVMSK) as usize;
            let max_count = UAT_NPTE - idx;
            let count = (((end - iova) >> UAT_PGBIT) as usize).min(max_count);
            let phys = pt_addr[0].unwrap();
            mod_pr_debug!(
                "UATPageTable::with_pages: leaf PT at {:#x} idx {:#x} count {:#x} iova {:#x}\n",
                phys,
                idx,
                count,
                iova
            );
            // SAFETY: `phys` was read from a descriptor, and the borrow ends before this walk
            // frees any table.
            let pt = unsafe { self.table(phys, foreign) }?;
            pt.with_pointer_into_page(idx * PTE_SIZE, count * PTE_SIZE, |p| {
                let ptep = p as *const _ as *const Pte;
                // SAFETY: We know this is a valid pointer to PTEs and the range is valid and
                // checked by with_pointer_into_page().
                let ptes = unsafe { core::slice::from_raw_parts(ptep, count) };
                cb(iova, ptes)?;
                Ok(())
            })?;

            let block = 1 << (UAT_PGBIT + UAT_LVBIT);
            iova = align(iova + 1, block);
        }

        if free {
            for level in (0..UAT_LEVELS - 1).rev() {
                if let Some(phys) = pt_addr[level] {
                    mod_pr_debug!(
                        "UATPageTable::with_pages: free level {} {:#x?}\n",
                        level,
                        phys
                    );
                    // SAFETY: As above, and the walk is over, so nothing borrows this table.
                    drop(unsafe { Page::from_phys(phys) });
                }
            }
        }

        Ok(())
    }

    pub(crate) fn alloc_pages(&mut self, iova_range: Range<u64>) -> Result {
        mod_pr_debug!("UATPageTable::alloc_pages: {:#x?}\n", iova_range);
        self.with_pages(iova_range, true, false, |_, _| Ok(()))
    }

    /// Ensures the level-1 page table covering `slot_va` (a 32 MiB L2 slot) is allocated.
    pub(crate) fn ensure_l1(&mut self, slot_va: u64) -> Result {
        let slot_shift = UAT_PGBIT + UAT_LVBIT;
        if slot_va & ((1u64 << slot_shift) - 1) != 0 || self.ttb_page.is_none() {
            return Err(EINVAL);
        }
        let local = self
            .ias
            .local(&(slot_va..slot_va + UAT_PGSZ as u64))
            .ok_or(EINVAL)?;
        let l0_idx = ((local.start >> (UAT_PGBIT + 2 * UAT_LVBIT) as u64) & UAT_LVMSK) as usize;
        // SAFETY: `self.ttb` is owned by `self.ttb_page`.
        let l0 = unsafe { self.table(self.ttb, false) }?;
        l0.with_pointer_into_page(l0_idx * PTE_SIZE, PTE_SIZE, |p| {
            // SAFETY: Aligned within the page.
            let pte = unsafe { &*(p as *const Pte) };
            let cur = pte.load(Ordering::Relaxed);
            if cur == 0 {
                let page = Page::alloc_page(GFP_KERNEL | __GFP_ZERO)?;
                let phys = page.phys();
                if phys & !self.oas_mask != 0 {
                    return Err(ERANGE);
                }
                let val = page.into_phys() | PTE_TYPE_LEAF_TABLE;
                dma_mb(Write);
                pte.store(val, Ordering::Relaxed);
            } else if cur & PTE_TYPE_BITS != PTE_TYPE_LEAF_TABLE {
                return Err(EINVAL);
            }
            Ok(())
        })
    }

    /// Reads the raw level-1 descriptor for the 32 MiB L2 slot at `slot_va`, or `0` if empty.
    pub(crate) fn l2_descriptor(&mut self, slot_va: u64) -> Result<u64> {
        let slot_shift = UAT_PGBIT + UAT_LVBIT;
        if slot_va & ((1u64 << slot_shift) - 1) != 0 {
            return Err(EINVAL);
        }
        let local = self
            .ias
            .local(&(slot_va..slot_va + UAT_PGSZ as u64))
            .ok_or(EINVAL)?;
        let l0_idx = ((local.start >> (UAT_PGBIT + 2 * UAT_LVBIT) as u64) & UAT_LVMSK) as usize;
        let l1_idx = ((local.start >> slot_shift as u64) & UAT_LVMSK) as usize;
        // SAFETY: `self.ttb` is valid for the lifetime of `self`.
        let l0 = unsafe { self.table(self.ttb, false) }?;
        let l1_phys = l0.with_pointer_into_page(l0_idx * PTE_SIZE, PTE_SIZE, |p| {
            // SAFETY: Aligned within the page.
            let val = unsafe { &*(p as *const Pte) }.load(Ordering::Relaxed);
            if val & PTE_TYPE_BITS == PTE_TYPE_LEAF_TABLE {
                Ok(Some(val & self.oas_mask & (!UAT_PGMSK as u64)))
            } else {
                Ok(None)
            }
        })?;
        let Some(l1_phys) = l1_phys else {
            return Ok(0);
        };
        // SAFETY: `l1_phys` was read from an active L0 descriptor of `self`.
        let l1 = unsafe { self.table(l1_phys, false) }?;
        l1.with_pointer_into_page(l1_idx * PTE_SIZE, PTE_SIZE, |p| {
            // SAFETY: Aligned within the page.
            Ok(unsafe { &*(p as *const Pte) }.load(Ordering::Relaxed))
        })
    }

    /// Writes `desc` into the level-1 entry for the 32 MiB L2 slot at `slot_va`.
    ///
    /// Used to install or withdraw borrowed kernel L2 leaf tables in O(1) without transferring
    /// ownership. Callers must clear every borrowed descriptor back to `0` before dropping `self`.
    pub(crate) fn set_l2_descriptor(&mut self, slot_va: u64, desc: u64) -> Result {
        let slot_shift = UAT_PGBIT + UAT_LVBIT;
        if slot_va & ((1u64 << slot_shift) - 1) != 0 || self.ttb_page.is_none() {
            return Err(EINVAL);
        }
        if desc != 0 {
            self.ensure_l1(slot_va)?;
        }
        let local = self
            .ias
            .local(&(slot_va..slot_va + UAT_PGSZ as u64))
            .ok_or(EINVAL)?;
        let l0_idx = ((local.start >> (UAT_PGBIT + 2 * UAT_LVBIT) as u64) & UAT_LVMSK) as usize;
        let l1_idx = ((local.start >> slot_shift as u64) & UAT_LVMSK) as usize;
        // SAFETY: `self.ttb` is owned by `self.ttb_page`.
        let l0 = unsafe { self.table(self.ttb, false) }?;
        let l1_phys = l0.with_pointer_into_page(l0_idx * PTE_SIZE, PTE_SIZE, |p| {
            // SAFETY: Aligned within the page.
            let val = unsafe { &*(p as *const Pte) }.load(Ordering::Relaxed);
            if val & PTE_TYPE_BITS == PTE_TYPE_LEAF_TABLE {
                Ok(Some(val & self.oas_mask & (!UAT_PGMSK as u64)))
            } else {
                Ok(None)
            }
        })?;
        let Some(l1_phys) = l1_phys else {
            return Ok(());
        };
        // SAFETY: `l1_phys` was read from an active L0 descriptor of `self`.
        let l1 = unsafe { self.table(l1_phys, false) }?;
        l1.with_pointer_into_page(l1_idx * PTE_SIZE, PTE_SIZE, |p| {
            // SAFETY: Aligned within the page.
            unsafe { &*(p as *const Pte) }.store(desc, Ordering::Relaxed);
            Ok(())
        })
    }

    fn pte_bits(&self) -> u64 {
        if self.ttb_page.is_some() {
            // Owned page tables are userspace, so non-global
            PTE_TYPE_LEAF_TABLE | UAT_NON_GLOBAL
        } else {
            // The sole non-owned page table is kernelspace, so global
            PTE_TYPE_LEAF_TABLE
        }
    }

    pub(crate) fn map_pages(
        &mut self,
        iova_range: Range<u64>,
        mut phys: PhysAddr,
        prot: Prot,
        one_page: bool,
    ) -> Result {
        mod_pr_debug!(
            "UATPageTable::map_pages: {:#x?} {:#x?} {:?}\n",
            iova_range,
            phys,
            prot
        );
        if phys & (UAT_PGMSK as PhysAddr) != 0 {
            pr_err!("UATPageTable::map_pages: phys not aligned: {:#x?}\n", phys);
            return Err(EINVAL);
        }

        let pte_bits = self.pte_bits();

        self.with_pages(iova_range, true, false, |iova, ptes| {
            for (idx, pte) in ptes.iter().enumerate() {
                let ptev = pte.load(Ordering::Relaxed);
                if ptev != 0 {
                    pr_err!(
                        "UATPageTable::map_pages: Page at IOVA {:#x} is mapped (PTE: {:#x})\n",
                        iova + (idx * UAT_PGSZ) as u64,
                        ptev
                    );
                }
                pte.store(phys | prot.as_pte() | pte_bits, Ordering::Relaxed);
                if !one_page {
                    phys += UAT_PGSZ as PhysAddr;
                }
            }
            Ok(())
        })
    }

    pub(crate) fn reprot_pages(&mut self, iova_range: Range<u64>, prot: Prot) -> Result {
        mod_pr_debug!(
            "UATPageTable::reprot_pages: {:#x?} {:?}\n",
            iova_range,
            prot
        );
        self.with_pages(iova_range, false, false, |iova, ptes| {
            for (idx, pte) in ptes.iter().enumerate() {
                let ptev = pte.load(Ordering::Relaxed);
                if ptev & PTE_TYPE_BITS != PTE_TYPE_LEAF_TABLE {
                    pr_err!(
                        "UATPageTable::reprot_pages: Page at IOVA {:#x} is unmapped (PTE: {:#x})\n",
                        iova + (idx * UAT_PGSZ) as u64,
                        ptev
                    );
                    continue;
                }
                // `revoke_user()` may clear the entry meanwhile, and it must stay clear
                let _ = pte.compare_exchange(
                    ptev,
                    (ptev & !UAT_PROT_BITS) | prot.as_pte(),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
            }
            Ok(())
        })
    }

    pub(crate) fn unmap_pages(&mut self, iova_range: Range<u64>) -> Result {
        mod_pr_debug!("UATPageTable::unmap_pages: {:#x?}\n", iova_range);
        if iova_range.start < self.va_range.start || iova_range.end > self.va_range.end {
            return Err(EINVAL);
        }
        self.with_pages(iova_range, false, false, |iova, ptes| {
            for (idx, pte) in ptes.iter().enumerate() {
                if pte.load(Ordering::Relaxed) & PTE_TYPE_LEAF_TABLE == 0 {
                    pr_err!(
                        "UATPageTable::unmap_pages: Page at IOVA {:#x} already unmapped\n",
                        iova + (idx * UAT_PGSZ) as u64
                    );
                }
                pte.store(0, Ordering::Relaxed);
            }
            Ok(())
        })
    }

    #[cfg(CONFIG_DEV_COREDUMP)]
    pub(crate) fn dump_pages(&mut self, iova_range: Range<u64>) -> Result<KVVec<DumpedPage>> {
        let mut pages = KVVec::new();
        let oas_mask = self.oas_mask;
        let iova_base = self.ias.local(&iova_range).map_or(0, |local| local.base);
        self.with_pages(iova_range, false, false, |iova, ptes| {
            let iova = iova | iova_base;
            for (idx, ppte) in ptes.iter().enumerate() {
                let pte = ppte.load(Ordering::Relaxed);
                if (pte & PTE_TYPE_LEAF_TABLE) != PTE_TYPE_LEAF_TABLE {
                    continue;
                }
                let memattr = ((pte & UAT_MEMATTR_BITS) >> UAT_MEMATTR_SHIFT) as u8;

                if !(memattr == MEMATTR_CACHED || memattr == MEMATTR_UNCACHED) {
                    pages.push(
                        DumpedPage {
                            iova: iova + (idx * UAT_PGSZ) as u64,
                            pte,
                            data: None,
                        },
                        GFP_KERNEL,
                    )?;
                    continue;
                }
                let phys = pte & oas_mask & (!UAT_PGMSK as u64);
                // SAFETY: `&mut self` excludes our own unmaps during the dump, and a native GEM
                // keeps its pages until it is freed, which follows its unmap. Entries written by
                // the firmware, and imports, are trusted rather than proven to name pages that
                // stay allocated: an import's address is a DMA address, and its attachment can
                // be unmapped before its entries are removed.
                let src_page = match unsafe { BorrowedPage::from_phys(phys) } {
                    Some(page) => page,
                    None => {
                        pages.push(
                            DumpedPage {
                                iova: iova + (idx * UAT_PGSZ) as u64,
                                pte,
                                data: None,
                            },
                            GFP_KERNEL,
                        )?;
                        continue;
                    }
                };
                let dst_page = Page::alloc_page(GFP_KERNEL)?;
                // The GPU, the firmware and other CPUs may write the source page meanwhile, so the
                // copy is a best-effort snapshot that can be torn or stale.
                src_page.with_pointer_into_page(0, UAT_PGSZ, |src| {
                    // SAFETY: `src` maps the whole source page for this closure, and the page
                    // stays allocated as argued above.
                    let src = unsafe { SysMem::new(ptr::slice_from_raw_parts_mut(src, UAT_PGSZ)) };
                    dst_page.with_pointer_into_page(0, UAT_PGSZ, |dst| {
                        // SAFETY: `dst` maps the whole destination page, which we just allocated.
                        // It cannot be the source page as long as that page stays allocated. The
                        // copy is a C memcpy() that forms no reference to either page, so writers
                        // racing on the source can only tear it.
                        unsafe { SysMemBackend::copy_from_io(src, dst) };
                        Ok(())
                    })
                })?;
                pages.push(
                    DumpedPage {
                        iova: iova + (idx * UAT_PGSZ) as u64,
                        pte,
                        data: Some(dst_page),
                    },
                    GFP_KERNEL,
                )?;
            }
            Ok(())
        })?;
        Ok(pages)
    }
}

impl Drop for UatPageTable {
    fn drop(&mut self) {
        mod_pr_debug!("UATPageTable::drop range: {:#x?}\n", &self.va_range);
        if self
            .with_pages(self.va_range.clone(), false, true, |iova, ptes| {
                for (idx, pte) in ptes.iter().enumerate() {
                    if pte.load(Ordering::Relaxed) != 0 {
                        pr_err!(
                            "UATPageTable::drop: Leaked page at IOVA {:#x}\n",
                            iova + (idx * UAT_PGSZ) as u64
                        );
                    }
                }
                Ok(())
            })
            .is_err()
        {
            pr_err!("UATPageTable::drop failed to free page tables\n",);
        }
        if self.ttb_page.is_some() {
            mod_pr_debug!("UATPageTable::drop: Free TTB {:#x}\n", self.ttb);
            return;
        }
        // SAFETY: `new_with_ttb()` checked the TTB, and its caller keeps it alive while we exist.
        let ttb = unsafe { BorrowedPage::from_phys_unchecked(self.ttb) };
        // Return the firmware TTB as handed over, without references to the freed tables.
        if with_ttb_entries(&ttb, self.ias, &self.va_range, |ptes| {
            ptes.iter().for_each(|pte| pte.store(0, Ordering::Relaxed))
        })
        .is_err()
        {
            pr_err!("UATPageTable::drop failed to clear the TTB\n");
        }
    }
}
