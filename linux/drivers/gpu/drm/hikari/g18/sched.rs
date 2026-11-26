// SPDX-License-Identifier: MIT

//! Where the GPU sees the scheduler objects of a kernel allocator.
//!
//! The hardware names its queue and a job's register writes by lower-half GPU addresses, and
//! reads them before it selects the job's context. Such objects therefore need two addresses:
//! the firmware's, in the kernel window, and one in the slot of the job's context that is
//! shared with context 0. The second is the first plus a fixed offset.
//!
//! Every recorded block comes with something that keeps its memory allocated, which the record
//! owns: what the GPU may be shown never depends on anyone else keeping the memory.

use core::ops::Range;

use kernel::{
    io::PhysAddr,
    prelude::*, //
};

use crate::pgtable::UAT_PGSZ;

use super::context::GpuContext;

/// One block of the allocator: where the firmware sees it, the memory behind it, and what
/// keeps that memory allocated.
struct Block<B> {
    firmware: Range<u64>,
    segments: KVec<(PhysAddr, usize)>,
    backing: B,
    mirrored: bool,
}

/// The lower-half image of one firmware address range.
///
/// The memory of a block the GPU was shown is given back only when the mirror is dropped, and
/// then only if the GPU cluster cannot run: it never did, or it is off for good.
pub(crate) struct Mirror<B> {
    firmware: Range<u64>,
    gpu_base: u64,
    blocks: KVec<Block<B>>,
    /// Whether the GPU cluster may be running.
    live: bool,
}

impl<B> Mirror<B> {
    /// A mirror of `firmware` at GPU addresses from `gpu_base`, with nothing in it.
    pub(crate) fn new(firmware: Range<u64>, gpu_base: u64) -> Result<Self> {
        let mask = UAT_PGSZ as u64 - 1;
        if (firmware.start | firmware.end | gpu_base) & mask != 0 || firmware.start >= firmware.end
        {
            return Err(EINVAL);
        }
        gpu_base
            .checked_add(firmware.end - firmware.start)
            .ok_or(EINVAL)?;
        Ok(Self {
            firmware,
            gpu_base,
            blocks: KVec::new(),
            live: false,
        })
    }

    pub(crate) fn firmware_range(&self) -> Range<u64> {
        self.firmware.clone()
    }

    /// Records that the cluster is about to be powered on.
    pub(crate) fn power_on(&mut self) {
        self.live = true;
    }

    /// Records that the GPU stopped.
    ///
    /// # Safety
    ///
    /// The GPU cluster is off and is not powered on again while a context exists that
    /// [`Self::sync()`] mapped blocks into.
    pub(crate) unsafe fn power_off(&mut self) {
        self.live = false;
    }

    pub(crate) fn gpu_range(&self) -> Range<u64> {
        self.gpu_base..self.gpu_base + (self.firmware.end - self.firmware.start)
    }

    /// Checks that a block at `firmware` belongs here and makes room to record it.
    pub(crate) fn prepare(&mut self, firmware: &Range<u64>) -> Result {
        if firmware.start < self.firmware.start
            || firmware.end > self.firmware.end
            || firmware.start >= firmware.end
        {
            return Err(EINVAL);
        }
        self.blocks.reserve(1, GFP_KERNEL)?;
        Ok(())
    }

    /// Records a block that is now mapped at `firmware`, whose memory is `segments` in order
    /// and stays allocated for as long as `backing` exists. The GPU does not see it before
    /// [`Self::sync()`].
    pub(crate) fn add(
        &mut self,
        firmware: Range<u64>,
        segments: KVec<(PhysAddr, usize)>,
        backing: B,
    ) -> Result {
        self.prepare(&firmware)?;
        self.blocks.push(
            Block {
                firmware,
                segments,
                backing,
                mirrored: false,
            },
            GFP_KERNEL,
        )?;
        Ok(())
    }

    /// Drops the record of the block at `firmware` if the GPU was never shown it, and returns
    /// what kept its memory. For a block whose mapping for the firmware goes away.
    ///
    /// A block the GPU was shown stays recorded, with its memory, until the mirror is dropped.
    pub(crate) fn forget(&mut self, firmware: &Range<u64>) -> Option<B> {
        let index = self
            .blocks
            .iter()
            .position(|block| block.firmware == *firmware && !block.mirrored)?;
        self.blocks.remove(index).ok().map(|block| block.backing)
    }

    fn gpu(&self, firmware: u64) -> u64 {
        self.gpu_base + (firmware - self.firmware.start)
    }

    /// Maps every recorded block that the GPU does not see yet into `context`. A block that
    /// cannot be mapped is left out whole and tried again by the next call.
    ///
    /// # Safety
    ///
    /// - Each recorded backing keeps its segments allocated and valid for GPU access until dropped.
    /// - [`Self::power_on()`] is called before the GPU cluster is powered on.
    /// - `context` is not used by a GPU that runs after the mirror was dropped.
    pub(crate) unsafe fn sync(&mut self, context: &mut GpuContext) -> Result {
        for index in 0..self.blocks.len() {
            if self.blocks[index].mirrored {
                continue;
            }
            let gpu = self.gpu(self.blocks[index].firmware.start);
            // SAFETY: The record owns what keeps the block's memory, and keeps it at least
            // until the mirror is dropped, which by the safety requirements of this function
            // is not before the GPU stops using `context`; `drop()` leaks it if the cluster
            // may still run.
            unsafe { context.map_segments(gpu, &self.blocks[index].segments) }?;
            self.blocks[index].mirrored = true;
        }
        Ok(())
    }

    /// The GPU address of the object at `firmware`, once the GPU can see all `bytes` of it.
    pub(crate) fn gpu_address(&self, firmware: u64, bytes: usize) -> Result<u64> {
        let end = firmware.checked_add(bytes as u64).ok_or(EINVAL)?;
        let seen = self.blocks.iter().any(|block| {
            block.mirrored && block.firmware.start <= firmware && end <= block.firmware.end
        });
        if !seen || bytes == 0 {
            return Err(ENXIO);
        }
        Ok(self.gpu(firmware))
    }
}

impl<B> Drop for Mirror<B> {
    fn drop(&mut self) {
        if self.live {
            // The GPU may still use what it was shown
            core::mem::forget(core::mem::take(&mut self.blocks));
        }
    }
}
