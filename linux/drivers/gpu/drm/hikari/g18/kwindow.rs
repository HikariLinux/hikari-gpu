// SPDX-License-Identifier: MIT

//! The part of the firmware address window that holds kernel allocator objects.
//!
//! The objects' pages are not owned here. Whoever maps them hands over what keeps them
//! allocated, and gets it back only when the firmware can no longer reach them.

use core::mem::ManuallyDrop;
use core::ops::Range;

use kernel::{
    io::PhysAddr,
    prelude::*,
    sync::barrier::{
        dma_mb,
        Full, //
    }, //
};

use crate::pgtable::{
    Prot,
    SharedL2Table, //
};

/// Whether the coprocessors can translate through the window.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Reach {
    /// The GPU cluster was never powered on.
    Cold,
    /// The cluster may be on.
    Live,
    /// The cluster was powered off again.
    Off,
}

pub(crate) struct KernelWindow {
    table: ManuallyDrop<SharedL2Table>,
    range: Range<u64>,
    reach: Reach,
}

impl KernelWindow {
    /// Claims `range` of the firmware address window translated by the table at `l2_phys`.
    ///
    /// # Safety
    ///
    /// The requirements of [`SharedL2Table::new()`] hold for `l2_phys` and `range`, and the GPU
    /// cluster is off and stays off until [`Self::power_on()`].
    pub(crate) unsafe fn new(l2_phys: PhysAddr, range: Range<u64>, oas: u32) -> Result<Self> {
        Ok(Self {
            // SAFETY: By the safety requirements of this function.
            table: ManuallyDrop::new(unsafe { SharedL2Table::new(l2_phys, range.clone(), oas) }?),
            range,
            reach: Reach::Cold,
        })
    }

    pub(crate) fn range(&self) -> Range<u64> {
        self.range.clone()
    }

    /// Records that the cluster is about to be powered on. From here on nothing mapped in the
    /// window is given back, and the window keeps its tables, until [`Self::power_off()`].
    pub(crate) fn power_on(&mut self) {
        self.reach = Reach::Live;
    }

    /// Records that the coprocessors stopped.
    ///
    /// # Safety
    ///
    /// The GPU cluster is off and is not powered on again while the window exists.
    pub(crate) unsafe fn power_off(&mut self) {
        self.reach = Reach::Off;
    }

    /// Maps `size` bytes at `start` to the memory that `segments` lists in order, each as an
    /// address and a length. `reserved` bytes from `start`, at least `size`, must lie in the
    /// window; what exceeds `size` stays unmapped.
    ///
    /// Maps all of it or nothing. The caller must keep the memory allocated until
    /// [`Self::release()`] returns what does so.
    pub(crate) fn map(
        &mut self,
        start: u64,
        size: usize,
        reserved: usize,
        segments: impl Iterator<Item = (PhysAddr, usize)>,
        prot: Prot,
    ) -> Result {
        let end = start.checked_add(reserved as u64).ok_or(EINVAL)?;
        // The table checks the mapped part itself; what is only reserved it never sees
        if size == 0 || reserved < size || end > self.range.end {
            return Err(EINVAL);
        }

        let mut cursor = start;
        let mut left = size;
        let mut result = Ok(());
        for (phys, len) in segments {
            if left == 0 {
                break;
            }
            let len = len.min(left);
            result = self
                .table
                .map_pages(cursor..cursor + len as u64, phys, prot, false);
            if result.is_err() {
                break;
            }
            cursor += len as u64;
            left -= len;
        }
        if result.is_ok() && left != 0 {
            result = Err(EINVAL);
        }
        if let Err(e) = result {
            // Nobody was told these addresses yet
            if cursor != start && self.table.unmap_pages(start..cursor).is_err() {
                pr_err!(
                    "g18: kernel window {:#x}..{:#x} left mapped\n",
                    start,
                    cursor
                );
            }
            return Err(e);
        }
        // A walker must see the entries before anything that tells it to use the addresses
        dma_mb(Full);
        Ok(())
    }

    /// Ends the mapping of `range`, made by [`Self::map()`], whose memory `backing` keeps
    /// allocated.
    ///
    /// Returns `backing` for the caller to drop once the entries are cleared. While the
    /// coprocessors may run, or if clearing fails, the mapping stays and `backing` is leaked
    /// instead, so the memory is never reused.
    pub(crate) fn release<B>(&mut self, range: Range<u64>, backing: B) -> Option<B> {
        if self.reach == Reach::Live {
            core::mem::forget(backing);
            return None;
        }
        if self.table.unmap_pages(range.clone()).is_err() {
            pr_err!(
                "g18: kernel window {:#x}..{:#x} left mapped\n",
                range.start,
                range.end
            );
            core::mem::forget(backing);
            return None;
        }
        Some(backing)
    }
}

impl Drop for KernelWindow {
    fn drop(&mut self) {
        if self.reach == Reach::Live {
            // The coprocessors may still walk the tables
            return;
        }
        // SAFETY: The table is dropped exactly once, here, and no coprocessor can translate
        // through it: the cluster never ran or `power_off()` vouched that it is off.
        unsafe { ManuallyDrop::drop(&mut self.table) };
    }
}
