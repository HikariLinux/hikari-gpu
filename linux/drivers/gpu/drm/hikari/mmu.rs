// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! GPU UAT (MMU) management
//!
//! AGX GPUs use an MMU called the UAT, which is largely compatible with the ARM64 page table
//! format. This module manages the global MMU structures, including a shared handoff structure
//! that is used to coordinate VM management operations with the firmware, the TTBAT which points
//! to currently active GPU VM contexts, as well as the individual `Vm` operations to map and
//! unmap buffer objects into a single user or kernel address space.
//!
//! The actual page table management is in the `pt` module.

use core::fmt::Debug;
use core::mem::{
    size_of,
    ManuallyDrop, //
};
use core::num::NonZeroUsize;
use core::ops::Range;
use core::sync::atomic::{
    fence,
    AtomicBool,
    AtomicU32,
    AtomicU64,
    AtomicU8,
    Ordering, //
};

use core::cmp;

use kernel::{
    c_str,
    device,
    drm::{
        gpuvm,
        mm, //
    },
    error::Result,
    io::{
        memremap::{
            CacheType,
            MemRemap, //
        },
        PhysAddr, //
    },
    new_mutex,
    of::reserved_mem,
    prelude::*,
    scatterlist::SGTable,
    static_lock_class,
    sync::{
        aref::ARef,
        lock::{
            mutex::MutexBackend,
            Guard, //
        },
        Arc,
        Mutex,
        SetOnce, //
    },
    time::{
        delay::fsleep,
        Delta,
        Instant,
        Monotonic, //
    }, //
};

use crate::debug::*;
use crate::module_parameters;
use crate::no_debug;
use crate::{
    driver,
    fw,
    gem,
    hw,
    mem,
    pgtable,
    slotalloc,
    util::RangeExt, //
};

// KernelMapping protection types
pub(crate) use crate::pgtable::Prot;
pub(crate) use pgtable::prot::*;
pub(crate) use pgtable::{
    UatPageTable,
    UAT_PGBIT,
    UAT_PGMSK,
    UAT_PGSZ, //
};

use pgtable::UAT_IAS;

use pin_init;

const DEBUG_CLASS: DebugFlags = DebugFlags::Mmu;

/// PPL magic number for the handoff region
const PPL_MAGIC: u64 = 0x4b1d000000000002;

/// Largest range one ASC cache flush request can describe, in pages.
const MAX_FLUSH_PAGES: usize = u16::MAX as usize;

/// Longest time the firmware may hold the handoff lock.
const HANDOFF_LOCK_TIMEOUT: Delta = Delta::from_millis(100);

/// Number of supported context entries in the TTBAT
pub(crate) const UAT_NUM_CTX: usize = 64;
/// First context available for users
const UAT_USER_CTX_START: usize = 1;
/// Number of available user contexts
const UAT_USER_CTX: usize = UAT_NUM_CTX - UAT_USER_CTX_START;

/// Lower/user base VA
pub(crate) const IOVA_USER_BASE: u64 = UAT_PGSZ as u64;
/// Lower/user top VA
pub(crate) const IOVA_USER_TOP: u64 = 1 << (UAT_IAS as u64);
/// Lower/user VA range
pub(crate) const IOVA_USER_RANGE: Range<u64> = IOVA_USER_BASE..IOVA_USER_TOP;

/// Upper/kernel base VA
#[cfg(CONFIG_DEV_COREDUMP)]
const IOVA_TTBR1_BASE: u64 = 0xffffff8000000000;
/// Driver-managed kernel base VA
const IOVA_KERN_BASE: u64 = 0xffffffa000000000;
/// Driver-managed kernel top VA
const IOVA_KERN_TOP: u64 = 0xffffffb000000000;
/// Driver-managed kernel VA range
const IOVA_KERN_RANGE: Range<u64> = IOVA_KERN_BASE..IOVA_KERN_TOP;
/// Full kernel VA range
#[cfg(CONFIG_DEV_COREDUMP)]
const IOVA_KERN_FULL_RANGE: Range<u64> = IOVA_TTBR1_BASE..(!UAT_PGMSK as u64);

pub(crate) const TTBR_VALID: u64 = 0x1; // BIT(0)
pub(crate) const TTBR_ASID_SHIFT: usize = 48;

/// Address of a special dummy page?
//const IOVA_UNK_PAGE: u64 = 0x6f_ffff8000;
pub(crate) const IOVA_UNK_PAGE: u64 = IOVA_USER_TOP - 2 * UAT_PGSZ as u64;
/// User VA range excluding the unk page
pub(crate) const IOVA_USER_USABLE_RANGE: Range<u64> = IOVA_USER_BASE..IOVA_UNK_PAGE;

/// A pre-allocated memory region for UAT management
struct UatRegion {
    base: PhysAddr,
    map: MemRemap,
}

/// Handoff region flush info structure
#[repr(C)]
struct FlushInfo {
    state: AtomicU64,
    addr: AtomicU64,
    size: AtomicU64,
}

/// UAT Handoff region layout
#[repr(C)]
struct Handoff {
    magic_ap: AtomicU64,
    magic_fw: AtomicU64,

    lock_ap: AtomicU8,
    lock_fw: AtomicU8,
    // Implicit padding: 2 bytes
    turn: AtomicU32,
    cur_slot: AtomicU32,
    // Implicit padding: 4 bytes
    flush: [FlushInfo; UAT_NUM_CTX + 1],

    unk2: AtomicU8,
    // Implicit padding: 7 bytes
    unk3: AtomicU64,
}

const HANDOFF_SIZE: usize = size_of::<Handoff>();

/// One VM slot in the TTBAT
#[repr(C)]
pub(crate) struct SlotTTBS {
    pub(crate) ttb0: AtomicU64,
    pub(crate) ttb1: AtomicU64,
}

const SLOTS_SIZE: usize = UAT_NUM_CTX * size_of::<SlotTTBS>();

// We need at least page 0 (ttb0)
const PAGETABLES_SIZE: usize = UAT_PGSZ;

/// Inner data for a Vm instance. This is reference-counted by the outer Vm object.
struct VmInner {
    dev: driver::AsahiDevRef,
    is_kernel: bool,
    /// Whether this table uses the kernel context in TTB slot 0.
    kernel_slot: bool,
    va_range: Range<u64>,
    page_table: ManuallyDrop<UatPageTable>,
    mm: mm::Allocator<(), KernelMappingInner>,
    uat_inner: Arc<UatInner>,
    binding: Arc<Mutex<VmBinding>>,
    id: u64,
}

/// Slot binding-related inner data for a Vm instance.
struct VmBinding {
    active_users: usize,
    binding: Option<slotalloc::Guard<SlotInner>>,
    bind_token: Option<slotalloc::SlotToken>,
    ttb: u64,
    /// Slots that named this table and that the coprocessor may not have left since.
    loaded: u64,
}

/// Returns the bit of `slot` in a slot mask, or 0 for no slot.
fn slot_bit(slot: Option<u32>) -> u64 {
    slot.and_then(|slot| 1u64.checked_shl(slot)).unwrap_or(0)
}

/// Requires the UAT and firmware handoff locks.
fn table_slots(ttbs: &[SlotTTBS; UAT_NUM_CTX], table_base: PhysAddr) -> u64 {
    let mut slots = 0;
    for (slot, entry) in ttbs.iter().enumerate().skip(UAT_USER_CTX_START) {
        let ttb = table_base | TTBR_VALID | (slot as u64) << TTBR_ASID_SHIFT;
        if entry.ttb0.load(Ordering::SeqCst) == ttb {
            slots |= 1 << slot;
        }
    }
    slots
}

/// Requires the UAT and firmware handoff locks.
fn detach_table(ttbs: &[SlotTTBS; UAT_NUM_CTX], table_base: PhysAddr) -> u64 {
    let slots = table_slots(ttbs, table_base);
    for (slot, entry) in ttbs.iter().enumerate().skip(UAT_USER_CTX_START) {
        if slots & (1 << slot) != 0 {
            entry.ttb0.store(0, Ordering::SeqCst);
            entry.ttb1.store(0, Ordering::SeqCst);
        }
    }
    slots
}

/// DMA ranges of a GEM SG table, each with its offset in the GEM object.
///
/// A GEM SG table is created once and stays unchanged until it is freed or revoked, so a cache built
/// from it matches it whenever a bound `sg_table()` borrow of the same GEM is held.
type DmaRanges = KVVec<(usize, Range<usize>)>;

fn dma_ranges(sgt: &SGTable) -> Result<DmaRanges> {
    let mut ranges = KVVec::new();
    let mut offset: usize = 0;
    for range in sgt.iter() {
        let addr = range.dma_address() as usize;
        let len = range.dma_len() as usize;
        let end = addr.checked_add(len).ok_or(EINVAL)?;
        ranges.push((offset, addr..end), GFP_KERNEL)?;
        offset = offset.checked_add(len).ok_or(EINVAL)?;
    }
    Ok(ranges)
}

/// Checks that `ranges` cover `offset..offset + size` of the GEM with UAT-page-aligned segments.
fn check_dma_ranges(ranges: &DmaRanges, offset: usize, size: usize) -> Result {
    let end = offset.checked_add(size).ok_or(EINVAL)?;
    let mut covered = offset;

    for (range_offset, range) in ranges.iter() {
        if range.is_empty() || range_offset + range.len() <= offset {
            continue;
        }
        if *range_offset >= end {
            break;
        }
        if (range.start | range.len()) & UAT_PGMSK != 0 {
            return Err(EINVAL);
        }
        covered = range_offset + range.len();
    }

    if covered < end {
        return Err(EINVAL);
    }

    Ok(())
}

/// Number of preallocated VAs per GPUVM operation.
///
/// A map or unmap splits at most two existing VAs, and a map inserts one more. Each
/// `OpRemap::remap()` takes two VAs and returns the one it did not use, so three always suffice.
const STEP_VAS: usize = 3;

/// Context passed to the GPUVM split/merge callbacks.
struct StepContext<'a> {
    sgt: Option<&'a SGTable>,
    prot: Prot,
    single_page: bool,
    vas: [Option<gpuvm::GpuVaAlloc<VmInner>>; STEP_VAS],
}

impl<'a> StepContext<'a> {
    fn new(sgt: Option<&'a SGTable>, prot: Prot, single_page: bool, vas: usize) -> Result<Self> {
        let mut ctx = StepContext {
            sgt,
            prot,
            single_page,
            vas: [const { None }; STEP_VAS],
        };
        for va in ctx.vas.iter_mut().take(vas) {
            *va = Some(gpuvm::GpuVaAlloc::new(GFP_KERNEL)?);
        }
        Ok(ctx)
    }

    fn map(sgt: &'a SGTable, prot: Prot, single_page: bool) -> Result<Self> {
        Self::new(Some(sgt), prot, single_page, STEP_VAS)
    }

    fn unmap(vas: usize) -> Result<Self> {
        Self::new(None, Prot::default(), false, vas)
    }

    fn take_va(&mut self) -> Result<gpuvm::GpuVaAlloc<VmInner>> {
        self.vas.iter_mut().find_map(Option::take).ok_or(EINVAL)
    }

    fn put_va(&mut self, va: gpuvm::GpuVaAlloc<VmInner>) {
        if let Some(slot) = self.vas.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(va);
        }
    }
}

impl gpuvm::DriverGpuVm for VmInner {
    type Driver = driver::AsahiDriver;
    type Object = gem::Object;
    type VaData = ();
    type VmBoData = SetOnce<DmaRanges>;
    type SmContext<'ctx> = StepContext<'ctx>;

    fn sm_step_map<'op, 'ctx>(
        &mut self,
        op: gpuvm::OpMap<'op, Self>,
        ctx: &mut Self::SmContext<'ctx>,
    ) -> Result<gpuvm::OpMapped<'op, Self>> {
        let start = op.addr();
        let mut iova = start;
        let mut left = op.length() as usize;
        let mut offset = op.gem_offset() as usize;

        let one_page = ctx.single_page;
        let prot = ctx.prot;
        let sgt = ctx.sgt.ok_or(EINVAL)?;
        let va = ctx.take_va()?;

        let mut do_map = |mut addr: usize, mut len: usize, offset: &mut usize| -> Result<bool> {
            if left == 0 {
                return Ok(false);
            }

            if (addr | len) & UAT_PGMSK != 0 {
                self.unmap_partial(start..iova);
                return Err(EINVAL);
            }

            if *offset > 0 {
                let skip = len.min(*offset);
                addr += skip;
                len -= skip;
                *offset -= skip;
            }
            if len == 0 {
                return Ok(true);
            }

            len = if one_page { left } else { len.min(left) };

            mod_dev_dbg!(
                self.dev,
                "MMU: map: {:#x}:{:#x} -> {:#x} [OP={}]\n",
                addr,
                len,
                iova,
                one_page
            );

            if let Err(e) = self.page_table.map_pages(
                iova..(iova + len as u64),
                addr as PhysAddr,
                prot,
                one_page,
            ) {
                self.unmap_partial(start..iova);
                return Err(e);
            }

            left -= len;
            iova += len as u64;
            Ok(true)
        };

        if let Some(ranges) = op.vm_bo().data().as_ref() {
            let first = ranges
                .binary_search_by(|(range_offset, range)| {
                    if *range_offset > offset {
                        cmp::Ordering::Greater
                    } else if range_offset + range.len() <= offset {
                        cmp::Ordering::Less
                    } else {
                        cmp::Ordering::Equal
                    }
                })
                .map_err(|_| EINVAL)?;

            offset -= ranges[first].0;

            for (_, range) in &ranges[first..] {
                if !do_map(range.start, range.len(), &mut offset)? {
                    break;
                }
            }
        } else {
            for range in sgt.iter() {
                // TODO: proper DMA address/length handling
                let addr = range.dma_address() as usize;
                let len = range.dma_len() as usize;
                if !do_map(addr, len, &mut offset)? {
                    break;
                }
            }
        }

        if left != 0 {
            self.unmap_partial(start..iova);
            return Err(EINVAL);
        }

        Ok(op.insert(va, ()))
    }

    fn sm_step_unmap<'op, 'ctx>(
        &mut self,
        op: gpuvm::OpUnmap<'op, Self>,
        _ctx: &mut Self::SmContext<'ctx>,
    ) -> Result<gpuvm::OpUnmapped<'op, Self>> {
        let addr = op.va().addr();
        let len = op.va().length();

        mod_dev_dbg!(self.dev, "MMU: unmap: {:#x}:{:#x}\n", addr, len);

        self.page_table.unmap_pages(addr..(addr + len))?;

        for asid in self.slots() {
            fence(Ordering::SeqCst);
            mem::tlbi_range(asid as u8, addr as usize, len as usize);
            mod_dev_dbg!(
                self.dev,
                "MMU: flush range: asid={:#x} start={:#x} len={:#x}\n",
                asid,
                addr,
                len,
            );
            mem::sync();
        }

        let (unmapped, _va) = op.remove();
        Ok(unmapped)
    }

    fn sm_step_remap<'op, 'ctx>(
        &mut self,
        op: gpuvm::OpRemap<'op, Self>,
        ctx: &mut Self::SmContext<'ctx>,
    ) -> Result<gpuvm::OpRemapped<'op, Self>> {
        let orig_addr = op.va_to_unmap().addr();
        let orig_range = op.va_to_unmap().length();

        // Only unmap the hole between prev/next, if they exist
        let unmap_start = if let Some(prev) = op.prev() {
            prev.addr() + prev.length()
        } else {
            orig_addr
        };

        let unmap_end = if let Some(next) = op.next() {
            next.addr()
        } else {
            orig_addr + orig_range
        };

        mod_dev_dbg!(
            self.dev,
            "MMU: unmap for remap: {:#x}..{:#x} (from {:#x}:{:#x})\n",
            unmap_start,
            unmap_end,
            orig_addr,
            orig_range
        );

        let unmap_range = unmap_end - unmap_start;
        let vas = [ctx.take_va()?, ctx.take_va()?];

        self.page_table.unmap_pages(unmap_start..unmap_end)?;

        for asid in self.slots() {
            fence(Ordering::SeqCst);
            mem::tlbi_range(asid as u8, unmap_start as usize, unmap_range as usize);
            mod_dev_dbg!(
                self.dev,
                "MMU: flush range: asid={:#x} start={:#x} len={:#x}\n",
                asid,
                unmap_start,
                unmap_range,
            );
            mem::sync();
        }

        let (remapped, ret) = op.remap(vas, (), ());
        if let Some(va) = ret.unused_va {
            ctx.put_va(va);
        }
        Ok(remapped)
    }
}

impl VmInner {
    /// Fails once `Uat::revoke()` started. Callers hold the VM lock, which `revoke()` takes after
    /// setting the flag for the kernel VMs. User VMs map in ioctls and in firmware event handling,
    /// which its caller keeps out.
    fn admit(&self) -> Result {
        if self.uat_inner.revoked.load(Ordering::Acquire) {
            return Err(ENODEV);
        }
        Ok(())
    }

    /// Returns every slot that may still translate through this VM.
    fn slots(&self) -> impl Iterator<Item = u32> {
        let mut slots = if self.kernel_slot {
            1
        } else {
            self.binding.lock().loaded
        };
        core::iter::from_fn(move || {
            if slots == 0 {
                return None;
            }
            let slot = slots.trailing_zeros();
            slots &= slots - 1;
            Some(slot)
        })
    }

    /// Returns the translation table base for this Vm
    fn ttb(&self) -> u64 {
        self.page_table.ttb()
    }

    /// Map an `mm::Node` representing an mapping in VA space.
    fn map_node(
        &mut self,
        node: &mm::Node<(), KernelMappingInner>,
        sgt: &SGTable,
        prot: Prot,
    ) -> Result {
        let start = node.start();
        let mut iova = start;
        let mut offset = node.offset;
        let mut left = node.mapped_size;

        self.admit()?;

        // Preallocate the page tables, so a failure below cannot leave a partly written chunk
        self.page_table.alloc_pages(start..(start + left as u64))?;

        for range in sgt.iter() {
            if left == 0 {
                break;
            }

            // TODO: proper DMA address/length handling
            let mut addr = range.dma_address() as usize;
            let mut len: usize = range.dma_len() as usize;

            if (offset | addr | len | iova as usize) & UAT_PGMSK != 0 {
                dev_err!(
                    self.dev.as_ref(),
                    "MMU: KernelMapping {:#x}:{:#x} -> {:#x} is not page-aligned\n",
                    addr,
                    len,
                    iova
                );
                self.unmap_partial(start..iova);
                return Err(EINVAL);
            }

            if offset > 0 {
                let skip = len.min(offset);
                addr += skip;
                len -= skip;
                offset -= skip;
            }

            len = len.min(left);

            if len == 0 {
                continue;
            }

            mod_dev_dbg!(
                self.dev,
                "MMU: map: {:#x}:{:#x} -> {:#x}\n",
                addr,
                len,
                iova
            );

            if let Err(e) =
                self.page_table
                    .map_pages(iova..(iova + len as u64), addr as PhysAddr, prot, false)
            {
                self.unmap_partial(start..iova);
                return Err(e);
            }

            iova += len as u64;
            left -= len;
        }

        if left != 0 {
            self.unmap_partial(start..iova);
            return Err(EINVAL);
        }

        Ok(())
    }

    /// Unmap the part of a failed mapping that was already written to the page tables.
    fn unmap_partial(&mut self, range: Range<u64>) {
        if range.is_empty() {
            return;
        }

        if self.page_table.unmap_pages(range.clone()).is_err() {
            dev_err!(
                self.dev.as_ref(),
                "MMU: unmap {:#x}..{:#x} failed\n",
                range.start,
                range.end
            );
        }

        for asid in self.slots() {
            fence(Ordering::SeqCst);
            mem::tlbi_range(asid as u8, range.start as usize, range.range() as usize);
            mem::sync();
        }
    }
}

/// The unique GPUVM handle, which serializes VA and page table updates of one [`Vm`].
type LockedGpuVm = Arc<Mutex<gpuvm::UniqueRefGpuVm<VmInner>>>;

/// Shared reference to a virtual memory address space ([`Vm`]).
#[derive(Clone)]
pub(crate) struct Vm {
    id: u64,
    gpuvm: ARef<gpuvm::GpuVm<VmInner>>,
    inner: LockedGpuVm,
    dummy_obj: ARef<gem::Object>,
    binding: Arc<Mutex<VmBinding>>,
}
no_debug!(Vm);

/// Slot data for a [`Vm`] slot (nothing, we only care about the indices).
pub(crate) struct SlotInner();

impl slotalloc::SlotItem for SlotInner {
    type Data = ();
}

/// Represents a single user of a binding of a [`Vm`] to a slot.
///
/// The number of users is counted, and the slot will be freed when it drops to 0.
#[derive(Debug)]
pub(crate) struct VmBind(Vm, u32);

impl VmBind {
    /// Returns the slot that this `Vm` is bound to.
    pub(crate) fn slot(&self) -> u32 {
        self.1
    }
}

impl Drop for VmBind {
    fn drop(&mut self) {
        let mut binding = self.0.binding.lock();

        assert_ne!(binding.active_users, 0);
        binding.active_users -= 1;
        mod_pr_debug!(
            "MMU: slot {} active users {}\n",
            self.1,
            binding.active_users
        );
        if binding.active_users == 0 {
            binding.binding = None;
        }
    }
}

impl Clone for VmBind {
    fn clone(&self) -> VmBind {
        let mut binding = self.0.binding.lock();

        binding.active_users += 1;
        mod_pr_debug!(
            "MMU: slot {} active users {}\n",
            self.1,
            binding.active_users
        );
        VmBind(self.0.clone(), self.1)
    }
}

/// Inner data required for an object mapping into a [`Vm`].
pub(crate) struct KernelMappingInner {
    _gem: Option<ARef<gem::Object>>,
    owner: LockedGpuVm,
    uat_inner: Arc<UatInner>,
    prot: Prot,
    offset: usize,
    mapped_size: usize,
}

/// An object mapping into a [`Vm`], which reserves the address range from use by other mappings.
pub(crate) struct KernelMapping(mm::Node<(), KernelMappingInner>);

impl KernelMapping {
    /// Returns the IOVA base of this mapping
    pub(crate) fn iova(&self) -> u64 {
        self.0.start()
    }

    /// Returns the size of this mapping in bytes
    pub(crate) fn size(&self) -> usize {
        self.0.mapped_size
    }

    /// Returns the IOVA base of this mapping
    pub(crate) fn iova_range(&self) -> Range<u64> {
        self.0.start()..(self.0.start() + self.0.mapped_size as u64)
    }

    /// Keeps this mapping and the pages it maps until [`Uat::release()`], for memory the
    /// coprocessor may access until it is stopped and detached.
    pub(crate) fn retain_until_release(self) {
        let uat_inner = self.0.uat_inner.clone();
        let mut parked = uat_inner.parked.lock();
        if uat_inner.released.load(Ordering::Acquire) {
            core::mem::drop(parked);
            core::mem::drop(self);
            return;
        }
        if parked.reserve(1, GFP_KERNEL).is_err() {
            pr_err!(
                "MMU: leaking mapping {:#x}:{:#x}\n",
                self.iova(),
                self.size()
            );
            core::mem::forget(self);
            return;
        }
        parked
            .push_within_capacity(self)
            .unwrap_or_else(core::mem::forget);
    }

    /// Remap a cached mapping as uncached, then synchronously flush that range of VAs from the
    /// coprocessor cache. This is required to safely unmap cached/private mappings.
    ///
    /// Returns `false` if the coprocessor cache may still hold lines of this range.
    fn remap_uncached_and_flush(&mut self) -> bool {
        let mut vm = self.0.owner.lock();
        let owner = vm.data();

        mod_dev_dbg!(
            owner.dev,
            "MMU: remap as uncached {:#x}:{:#x}\n",
            self.iova(),
            self.size()
        );

        // Remap in-place as uncached.
        // Do not try to unmap the guard page (-1)
        let prot = self.0.prot.as_uncached();
        if owner
            .page_table
            .reprot_pages(self.iova_range(), prot)
            .is_err()
        {
            dev_err!(
                owner.dev.as_ref(),
                "MMU: remap {:#x}:{:#x} failed\n",
                self.iova(),
                self.size()
            );
        }
        fence(Ordering::SeqCst);

        // Drop translations that still carry the cached attribute
        for asid in owner.slots() {
            mem::tlbi_range(asid as u8, self.iova() as usize, self.size());
            mem::sync();
        }

        // A stopped coprocessor holds no lines to flush
        if self.0.uat_inner.released.load(Ordering::Acquire) {
            return true;
        }

        let flush_slot = if owner.is_kernel {
            // Kernel mappings use the dedicated flush slot.
            UAT_NUM_CTX as u32
        } else {
            let binding = owner.binding.lock();
            if binding.loaded == 0 {
                return true;
            }
            let uat_inner = self.0.uat_inner.lock();
            if uat_inner.handoff().lock().is_err() {
                return false;
            }
            let active = uat_inner
                .handoff()
                .current_slot()
                .filter(|slot| binding.loaded & slot_bit(Some(*slot)) != 0)
                .map(|slot| {
                    (
                        slot,
                        uat_inner.ttbs()[slot as usize].ttb0.load(Ordering::Relaxed),
                    )
                });
            uat_inner.handoff().unlock();
            let Some((slot, current_ttb)) = active else {
                return true;
            };
            let ttb = owner.ttb() | TTBR_VALID | (slot as u64) << TTBR_ASID_SHIFT;
            if self.0.uat_inner.revoked.load(Ordering::Acquire) {
                return false;
            }
            if current_ttb != ttb {
                return uat_inner.displaced & slot_bit(Some(slot)) == 0;
            }
            slot
        };

        // FIXME: There is a race here, though it'll probably never happen in practice.
        // In theory, it's possible for the ASC to finish using our slot, whatever command
        // it was processing to complete, the slot to be lost to another context, and the ASC
        // to begin using it again with a different page table, thus faulting when it gets a
        // flush request here. In practice, the chance of this happening is probably vanishingly
        // small, as all 62 other slots would have to be recycled or in use before that slot can
        // be reused, and the ASC using user contexts at all is very rare.

        // Still, the locking around UAT/Handoff/TTBs should probably be redesigned to better
        // model the interactions with the firmware and avoid these races.
        // Possibly TTB changes should be tied to slot locks:

        // Flush:
        //  - Can early check handoff here (no need to lock).
        //      If user slot and it doesn't match the active ASC slot,
        //      we can elide the flush as the ASC guarantees it flushes
        //      TLBs/caches when it switches context. We just need a
        //      barrier to ensure ordering.
        //  - Lock TTB slot
        //      - If user ctx:
        //          - Lock handoff AP-side
        //              - Lock handoff dekker
        //                  - Check TTB & handoff cur ctx
        //      - Perform flush if necessary
        //          - This implies taking the fwring lock
        //
        // TTB change:
        //  - lock TTB slot
        //      - lock handoff AP-side
        //          - lock handoff dekker
        //              change TTB

        // Lock this flush slot
        let flush = self.0.uat_inner.lock_flush(flush_slot);
        let fail = |e: Error| {
            dev_err!(
                owner.dev.as_ref(),
                "MMU: ASC cache flush {:#x}:{:#x} failed (err: {:?})\n",
                self.iova(),
                self.size(),
                e
            );
            false
        };

        let gpu = match self.0.uat_inner.link.with(|live| Ok(live.gpu()?.clone())) {
            Ok(gpu) => gpu,
            Err(e) => return fail(e),
        };

        // Tell the firmware to flush the range, in requests its page count can describe
        let end = self.iova() + self.size() as u64;
        let mut addr = self.iova();
        while addr < end {
            let size = (end - addr).min((MAX_FLUSH_PAGES as u64) << UAT_PGBIT);
            flush.begin_flush(addr, size);
            let cmd = fw::channels::FwCtlMsg {
                addr: fw::types::U64(addr),
                unk_8: 0,
                slot: flush_slot,
                page_count: (size >> UAT_PGBIT) as u16,
                unk_12: 2, // ?
            };
            let res = gpu.fwctl(cmd);
            flush.end_flush();
            if let Err(e) = res {
                return fail(e);
            }
            addr += size;
        }

        // Slot is unlocked here
        true
    }
}
no_debug!(KernelMapping);

impl Drop for KernelMapping {
    fn drop(&mut self) {
        // This is the main unmap function for UAT mappings.
        // The sequence of operations here is finicky, due to the interaction
        // between cached GFX ASC mappings and the page tables. These mappings
        // always have to be flushed from the cache before being unmapped.

        // For uncached mappings, just unmapping and flushing the TLB is sufficient.

        // For cached mappings, this is the required sequence:
        // 1. Remap it as uncached
        // 2. Flush the TLB range
        // 3. If kernel VA mapping OR user VA mapping and handoff.current_slot() == slot:
        //    a. Take a lock for this slot
        //    b. Write the flush range to the right context slot in handoff area
        //    c. Issue a cache invalidation request via FwCtl queue
        //    d. Poll for completion via queue
        //    e. Check for completion flag in the handoff area
        //    f. Drop the lock
        // 4. Unmap
        // 5. Flush the TLB range again

        if self.0.prot.is_cached_noncoherent() {
            mod_pr_debug!(
                "MMU: remap as uncached {:#x}:{:#x}\n",
                self.iova(),
                self.size()
            );
            if !self.remap_uncached_and_flush() {
                // Dirty lines may still be written back, so the pages must never be reused.
                if let Some(gem) = self.0.as_mut().inner_mut()._gem.take() {
                    pr_warn!(
                        "MMU: retaining unflushed pages {:#x}:{:#x}\n",
                        self.iova(),
                        self.size()
                    );
                    core::mem::forget(gem);
                }
            }
        }

        let mut vm = self.0.owner.lock();
        let owner = vm.data();
        mod_dev_dbg!(
            owner.dev,
            "MMU: unmap {:#x}:{:#x}\n",
            self.iova(),
            self.size()
        );

        if owner.page_table.unmap_pages(self.iova_range()).is_err() {
            dev_err!(
                owner.dev.as_ref(),
                "MMU: unmap {:#x}:{:#x} failed\n",
                self.iova(),
                self.size()
            );
        }

        for asid in owner.slots() {
            fence(Ordering::SeqCst);
            mem::tlbi_range(asid as u8, self.iova() as usize, self.size());
            mod_dev_dbg!(
                owner.dev,
                "MMU: flush range: asid={:#x} start={:#x} len={:#x}\n",
                asid,
                self.iova(),
                self.size()
            );
            mem::sync();
        }
    }
}

/// Shared UAT global data structures
struct UatShared {
    kernel_ttb1: u64,
    map_kernel_to_user: bool,
    /// Slots replaced while current, not yet observed inactive at a later bind.
    displaced: u64,
    handoff_rgn: UatRegion,
    ttbs_rgn: UatRegion,
}

impl UatShared {
    /// Returns the handoff region area
    fn handoff(&self) -> &Handoff {
        // SAFETY: Firmware updates the handoff region only with coherent accesses matching the
        // atomics of `Handoff`.
        // `Uat::make_inner()` checked that the region fits it, so this cannot fail.
        unsafe { self.handoff_rgn.map.as_ref() }.unwrap()
    }

    /// Returns the TTBAT area
    fn ttbs(&self) -> &[SlotTTBS; UAT_NUM_CTX] {
        // SAFETY: Firmware updates the TTBAT only with coherent accesses matching the atomics of
        // `SlotTTBS`.
        // `Uat::make_inner()` checked that the region fits it, so this cannot fail.
        unsafe { self.ttbs_rgn.map.as_ref() }.unwrap()
    }
}

// SAFETY: Nothing here is unsafe to send across threads.
unsafe impl Send for UatShared {}

/// Inner data for the top-level UAT instance.
#[pin_data]
struct UatInner {
    #[pin]
    shared: Mutex<UatShared>,
    #[pin]
    handoff_flush: [Mutex<HandoffFlush>; UAT_NUM_CTX + 1],
    #[pin]
    retired: Mutex<KVec<RetiredTable>>,
    #[pin]
    parked: Mutex<KVec<KernelMapping>>,
    /// The TTB of every live user `Vm`, from `Uat::new_vm()` until its `VmInner` drops.
    /// `VmInner::drop()` removes it under this lock before it frees or retires the table.
    #[pin]
    user_roots: Mutex<KVec<PhysAddr>>,
    /// Set once the firmware and GPU stopped and no TTB slot is in use.
    released: AtomicBool,
    /// Set when `Uat::revoke()` starts clearing tables while the firmware and GPU may still run.
    revoked: AtomicBool,
    link: Arc<driver::LiveLink>,
}

/// Page tables of a dropped `Vm` that the coprocessor may still walk.
struct RetiredTable {
    table_base: PhysAddr,
    /// The slots through which the coprocessor may still walk the table.
    loaded: u64,
    _table: UatPageTable,
}

impl UatInner {
    /// Take the lock on the shared data and return the guard.
    fn lock(&self) -> Guard<'_, UatShared, MutexBackend> {
        self.shared.lock()
    }

    /// Keeps `table` until the coprocessor is outside every slot in `loaded`.
    fn retire(&self, table_base: PhysAddr, loaded: u64, table: UatPageTable) {
        let mut retired = self.retired.lock();
        if retired.reserve(1, GFP_KERNEL).is_err() {
            pr_err!("MMU: leaking table {:#x}\n", table_base);
            core::mem::forget(table);
            return;
        }
        retired
            .push_within_capacity(RetiredTable {
                table_base,
                loaded,
                _table: table,
            })
            .unwrap_or_else(core::mem::forget);
    }

    /// Removes `ttb` from `user_roots`, if it is there.
    fn remove_user_root(&self, ttb: PhysAddr) {
        self.user_roots.lock().retain(|r| *r != ttb);
    }

    /// Detaches retired tables from their slots and frees those the coprocessor has left.
    fn reap(&self) {
        let mut retired = self.retired.lock();
        if retired.is_empty() {
            return;
        }

        let shared = self.lock();
        if shared.handoff().lock().is_err() {
            return;
        }
        let cur = shared.handoff().current_slot();
        let ttbs = shared.ttbs();
        let mut stale = 0u64;
        for r in retired.iter_mut() {
            let slots = detach_table(ttbs, r.table_base);
            r.loaded |= slots;
            stale |= slots;
        }
        shared.handoff().unlock();
        core::mem::drop(shared);

        for slot in (0..UAT_NUM_CTX).filter(|slot| stale & (1 << slot) != 0) {
            mem::tlbi_asid(slot as u8);
        }
        mem::sync();

        // A slot the coprocessor enters later no longer points at these tables.
        retired.retain(|r| r.loaded & slot_bit(cur) != 0);
    }

    /// Take a lock on a handoff flush slot and return the guard.
    fn lock_flush(&self, slot: u32) -> Guard<'_, HandoffFlush, MutexBackend> {
        self.handoff_flush[slot as usize].lock()
    }
}

/// Top-level UAT manager object
pub(crate) struct Uat {
    dev: driver::AsahiDevRef,
    cfg: &'static hw::HwConfig,

    inner: Arc<UatInner>,
    slots: slotalloc::SlotAllocator<SlotInner>,

    kernel_vm: ManuallyDrop<Vm>,
    kernel_lower_vm: ManuallyDrop<Vm>,
    /// Whether slot 0 points at the kernel VMs.
    roots_installed: bool,
}

impl Handoff {
    /// Lock the handoff region from firmware access
    ///
    /// Fails with `ETIMEDOUT`, without holding the lock, if the firmware keeps it.
    fn lock(&self) -> Result {
        let start = Instant::<Monotonic>::now();
        self.lock_ap.store(1, Ordering::Relaxed);
        fence(Ordering::SeqCst);

        while self.lock_fw.load(Ordering::Relaxed) != 0 {
            if start.elapsed() > HANDOFF_LOCK_TIMEOUT {
                self.lock_ap.store(0, Ordering::Release);
                return Err(ETIMEDOUT);
            }
            if self.turn.load(Ordering::Relaxed) != 0 {
                self.lock_ap.store(0, Ordering::Relaxed);
                while self.turn.load(Ordering::Relaxed) != 0 {
                    if start.elapsed() > HANDOFF_LOCK_TIMEOUT {
                        return Err(ETIMEDOUT);
                    }
                    core::hint::spin_loop();
                }
                self.lock_ap.store(1, Ordering::Relaxed);
                fence(Ordering::SeqCst);
            }
            core::hint::spin_loop();
        }
        fence(Ordering::Acquire);
        Ok(())
    }

    /// Unlock the handoff region, allowing firmware access
    fn unlock(&self) {
        self.turn.store(1, Ordering::Relaxed);
        self.lock_ap.store(0, Ordering::Release);
    }

    /// Returns the current Vm slot mapped by the firmware for lower/unprivileged access, if any.
    fn current_slot(&self) -> Option<u32> {
        let slot = self.cur_slot.load(Ordering::Relaxed);
        if slot == 0 || slot == u32::MAX {
            None
        } else {
            Some(slot)
        }
    }

    /// Initialize the handoff region
    fn init(&self) -> Result {
        self.magic_ap.store(PPL_MAGIC, Ordering::Relaxed);
        self.cur_slot.store(0, Ordering::Relaxed);
        self.unk3.store(0, Ordering::Relaxed);
        fence(Ordering::SeqCst);

        let start = Instant::<Monotonic>::now();
        const TIMEOUT: Delta = Delta::from_millis(1000);

        self.lock()?;
        while start.elapsed() < TIMEOUT {
            if self.magic_fw.load(Ordering::Relaxed) == PPL_MAGIC {
                break;
            } else {
                self.unlock();
                fsleep(Delta::from_millis(10));
                self.lock()?;
            }
        }

        if self.magic_fw.load(Ordering::Relaxed) != PPL_MAGIC {
            self.unlock();
            pr_err!("Handoff: Failed to initialize (firmware not running?)\n");
            return Err(EIO);
        }

        self.unlock();

        for i in 0..=UAT_NUM_CTX {
            self.flush[i].state.store(0, Ordering::Relaxed);
            self.flush[i].addr.store(0, Ordering::Relaxed);
            self.flush[i].size.store(0, Ordering::Relaxed);
        }
        fence(Ordering::SeqCst);
        Ok(())
    }
}

/// Represents a single flush info slot in the handoff region.
///
/// # Invariants
/// The pointer is valid and there is no aliasing HandoffFlush instance.
struct HandoffFlush(*const FlushInfo);

// SAFETY: These pointers are safe to send across threads.
unsafe impl Send for HandoffFlush {}

impl HandoffFlush {
    /// Set up a flush operation for the coprocessor
    fn begin_flush(&self, start: u64, size: u64) {
        // SAFETY: Per the type invariant, this is safe
        let flush = unsafe { self.0.as_ref().unwrap() };

        let state = flush.state.load(Ordering::Relaxed);
        if state != 0 {
            pr_err!("Handoff: expected flush state 0, got {}\n", state);
        }
        flush.addr.store(start, Ordering::Relaxed);
        flush.size.store(size, Ordering::Relaxed);
        flush.state.store(1, Ordering::Relaxed);
    }

    /// Complete a flush operation for the coprocessor
    fn end_flush(&self) {
        // SAFETY: Per the type invariant, this is safe
        let flush = unsafe { self.0.as_ref().unwrap() };
        let state = flush.state.load(Ordering::Relaxed);
        if state != 2 {
            pr_err!("Handoff: expected flush state 2, got {}\n", state);
        }
        flush.state.store(0, Ordering::Relaxed);
    }
}

impl Vm {
    /// Create a new virtual memory address space
    fn new(
        dev: &driver::AsahiDevice,
        uat_inner: Arc<UatInner>,
        kernel_range: Range<u64>,
        cfg: &'static hw::HwConfig,
        ttb: Option<PhysAddr>,
        kernel_slot: bool,
        id: u64,
    ) -> Result<Vm> {
        let dummy_obj = gem::new_kernel_object(dev, UAT_PGSZ)?;
        let is_kernel = ttb.is_some();

        let page_table = if let Some(ttb) = ttb {
            // SAFETY: Only `Uat::new()` passes a TTB: the base of the reserved "pagetables" region,
            // which is never freed, for its one kernel VM. Bootloader tables outside
            // `IOVA_KERN_RANGE` are assumed to persist; only crash dumps read them.
            // FIXME: A kernel VM of a previous `Uat` may outlive unbind. Until rebind excludes it,
            // a second owner is only caught by the EBUSY check, once the old one has a table.
            unsafe {
                UatPageTable::new_with_ttb(
                    ttb,
                    IOVA_KERN_RANGE,
                    pgtable::InputWidth::LEGACY,
                    cfg.uat_oas,
                )
            }?
        } else {
            UatPageTable::new(pgtable::InputWidth::LEGACY, cfg.uat_oas)?
        };

        let (va_range, gpuvm_range) = if is_kernel {
            (IOVA_KERN_RANGE, kernel_range.clone())
        } else {
            (IOVA_USER_RANGE, IOVA_USER_USABLE_RANGE)
        };

        let mm = mm::Allocator::new(va_range.start, va_range.range(), ())?;

        let binding = Arc::pin_init(
            new_mutex!(
                VmBinding {
                    binding: None,
                    bind_token: None,
                    active_users: 0,
                    ttb: page_table.ttb(),
                    loaded: 0,
                },
                "VmBinding",
            ),
            GFP_KERNEL,
        )?;

        let unique = gpuvm::GpuVm::<VmInner>::new::<Error, _>(
            c_str!("Asahi::GpuVm"),
            dev,
            &dummy_obj.gem,
            gpuvm_range,
            kernel_range,
            VmInner {
                dev: dev.into(),
                va_range,
                is_kernel,
                kernel_slot,
                page_table: ManuallyDrop::new(page_table),
                mm,
                uat_inner,
                binding: binding.clone(),
                id,
            },
        )?;

        Ok(Vm {
            id,
            gpuvm: ARef::from(&*unique),
            inner: Arc::pin_init(new_mutex!(unique, "Vm::inner"), GFP_KERNEL)?,
            dummy_obj: dummy_obj.gem.clone(),
            binding,
        })
    }

    /// Get the translation table base for this Vm
    fn ttb(&self) -> u64 {
        self.binding.lock().ttb
    }

    /// Map a GEM object (using its `SGTable`) into this Vm at a free address in a given range.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn map_in_range(
        &self,
        dev: &device::Device<device::Bound>,
        gem: &gem::Object,
        object_range: Range<usize>,
        alignment: u64,
        range: Range<u64>,
        prot: Prot,
        guard: bool,
    ) -> Result<KernelMapping> {
        let size = object_range.range();
        let sgt = gem.sg_table(dev)?;
        let mut vm = self.inner.lock();
        let inner = vm.data();

        let uat_inner = inner.uat_inner.clone();
        let node = inner.mm.insert_node_in_range(
            KernelMappingInner {
                owner: self.inner.clone(),
                uat_inner,
                prot,
                _gem: Some(gem.into()),
                offset: object_range.start,
                mapped_size: size,
            },
            (size + if guard { UAT_PGSZ } else { 0 }) as u64, // Add guard page
            alignment,
            0,
            range.start,
            range.end,
            mm::InsertMode::Best,
        )?;

        inner.map_node(&node, sgt, prot)?;
        Ok(KernelMapping(node))
    }

    /// Map a GEM object into this Vm at a specific address.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn map_at(
        &self,
        dev: &device::Device<device::Bound>,
        addr: u64,
        size: usize,
        gem: ARef<gem::Object>,
        prot: Prot,
        guard: bool,
    ) -> Result<KernelMapping> {
        let sgt = gem.sg_table(dev)?;
        let mut vm = self.inner.lock();
        let inner = vm.data();

        let uat_inner = inner.uat_inner.clone();
        let node = inner.mm.reserve_node(
            KernelMappingInner {
                owner: self.inner.clone(),
                uat_inner,
                prot,
                _gem: Some(gem.clone()),
                offset: 0,
                mapped_size: size,
            },
            addr,
            (size + if guard { UAT_PGSZ } else { 0 }) as u64, // Add guard page
            0,
        )?;

        inner.map_node(&node, sgt, prot)?;
        Ok(KernelMapping(node))
    }

    /// Map a range of a GEM object into this Vm using GPUVM.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bind_object(
        &self,
        dev: &device::Device<device::Bound>,
        gem: &gem::Object,
        addr: u64,
        size: u64,
        offset: u64,
        prot: Prot,
        single_page: bool,
    ) -> Result {
        if size == 0 {
            return Err(EINVAL);
        }

        let sgt = gem.sg_table(dev)?;
        // Mapping needs a complete context
        let mut ctx = StepContext::map(sgt, prot, single_page)?;
        let vm_bo = self.gpuvm.obtain(gem, SetOnce::new())?;
        let ret = self.bind_vm_bo(&vm_bo, addr, size, offset, &mut ctx);

        // Free vm_bos left without VAs by this bind, ours if it failed, outside the VM lock
        core::mem::drop(vm_bo);
        self.gpuvm.deferred_cleanup();
        ret
    }

    fn bind_vm_bo(
        &self,
        vm_bo: &gpuvm::GpuVmBo<VmInner>,
        addr: u64,
        size: u64,
        offset: u64,
        ctx: &mut StepContext<'_>,
    ) -> Result {
        if let (None, Some(sgt)) = (vm_bo.data().as_ref(), ctx.sgt) {
            vm_bo.data().populate(dma_ranges(sgt)?);
        }

        // GPUVM runs the unmap and remap steps for overlapping VAs before the map step, so reject
        // an unmappable range before any of them.
        let ranges = vm_bo.data().as_ref().ok_or(EINVAL)?;
        let accessed = if ctx.single_page {
            UAT_PGSZ as u64
        } else {
            size
        };
        check_dma_ranges(ranges, offset.try_into()?, accessed.try_into()?)?;

        let mut vm = self.inner.lock();
        vm.data_ref().admit()?;

        // Preallocate the page tables, to fail early if we ENOMEM
        vm.data().page_table.alloc_pages(addr..(addr + size))?;

        if (addr | size | offset) & (UAT_PGMSK as u64) != 0 {
            dev_err!(
                vm.data_ref().dev.as_ref(),
                "MMU: Map step {:#x} [{:#x}] -> {:#x} is not page-aligned\n",
                offset,
                size,
                addr
            );
            return Err(EINVAL);
        }

        mod_dev_dbg!(
            vm.data_ref().dev,
            "MMU: sm_map: {:#x} [{:#x}] -> {:#x}\n",
            offset,
            size,
            addr
        );
        vm.sm_map(gpuvm::OpMapRequest {
            addr,
            range: size,
            gem_offset: offset,
            vm_bo,
            context: ctx,
        })
    }

    /// Add a direct MMIO mapping to this Vm at a free address.
    pub(crate) fn map_io(
        &self,
        iova: u64,
        phys: usize,
        size: usize,
        prot: Prot,
    ) -> Result<KernelMapping> {
        let mut vm = self.inner.lock();
        let inner = vm.data();
        inner.admit()?;

        if (iova as usize | phys | size) & UAT_PGMSK != 0 {
            dev_err!(
                inner.dev.as_ref(),
                "MMU: KernelMapping {:#x}:{:#x} -> {:#x} is not page-aligned\n",
                phys,
                size,
                iova
            );
            return Err(EINVAL);
        }

        dev_info!(
            inner.dev.as_ref(),
            "MMU: IO map: {:#x}:{:#x} -> {:#x}\n",
            phys,
            size,
            iova
        );

        let uat_inner = inner.uat_inner.clone();
        let node = inner.mm.reserve_node(
            KernelMappingInner {
                owner: self.inner.clone(),
                uat_inner,
                prot,
                _gem: None,
                offset: 0,
                mapped_size: size,
            },
            iova,
            size as u64,
            0,
        )?;

        inner
            .page_table
            .map_pages(iova..(iova + size as u64), phys as PhysAddr, prot, false)?;
        Ok(KernelMapping(node))
    }

    /// Unmap everything in an address range.
    pub(crate) fn unmap_range(&self, iova: u64, size: u64) -> Result {
        let mut ctx = StepContext::unmap(STEP_VAS)?;
        let ret = {
            let mut vm = self.inner.lock();

            mod_dev_dbg!(
                vm.data_ref().dev,
                "MMU: sm_unmap: {:#x}:{:#x}\n",
                iova,
                size
            );
            vm.sm_unmap(iova, size, &mut ctx)
        };

        self.gpuvm.deferred_cleanup();
        ret
    }

    /// Drop mappings for a given bo.
    pub(crate) fn drop_mappings(&self, gem: &gem::Object) -> Result {
        let ret = self
            .gpuvm
            .find_bo(gem)
            .map_or(Ok(()), |bo| self.unmap_vm_bo(&bo));

        self.gpuvm.deferred_cleanup();
        ret
    }

    fn unmap_vm_bo(&self, bo: &gpuvm::GpuVmBo<VmInner>) -> Result {
        // Removing whole mappings only does unmaps, so no preallocated VAs
        let mut ctx = StepContext::unmap(0)?;
        let mut vm = self.inner.lock();

        mod_dev_dbg!(vm.data_ref().dev, "MMU: bo_unmap\n");
        while let Some(range) = bo.first_va_range() {
            vm.sm_unmap(range.start, range.range(), &mut ctx)?;
        }
        mod_dev_dbg!(vm.data_ref().dev, "MMU: bo_unmap done\n");
        Ok(())
    }

    /// Returns the dummy GEM object used to hold the shared DMA reservation locks
    pub(crate) fn get_resv_obj(&self) -> ARef<gem::Object> {
        self.dummy_obj.clone()
    }

    /// Check whether an object is external to this GpuVm
    pub(crate) fn is_extobj(&self, gem: &gem::Object) -> bool {
        self.gpuvm.is_extobj(gem)
    }

    /// Free GPUVM BOs whose last mapping has been removed
    pub(crate) fn bo_deferred_cleanup(&self) {
        self.gpuvm.deferred_cleanup()
    }
}

impl Drop for VmInner {
    fn drop(&mut self) {
        self.uat_inner.remove_user_root(self.ttb());

        let mut binding = self.binding.lock();
        assert_eq!(binding.active_users, 0);
        let mut retire = None;
        let bound = binding.bind_token.is_some();

        mod_pr_debug!(
            "VmInner::Drop [{}]: bind_token={:?}\n",
            self.id,
            binding.bind_token
        );

        if binding
            .bind_token
            .take()
            .filter(|_| {
                !self.uat_inner.released.load(Ordering::Acquire)
                    && !self.uat_inner.revoked.load(Ordering::Acquire)
            })
            .is_some()
        {
            let uat_inner = self.uat_inner.lock();
            if uat_inner.handoff().lock().is_err() {
                retire = Some((self.ttb(), binding.loaded));
            } else {
                let cur = uat_inner.handoff().current_slot();
                let stale = detach_table(uat_inner.ttbs(), self.ttb());
                let loaded = (binding.loaded | stale) & slot_bit(cur);
                if loaded != 0 {
                    retire = Some((self.ttb(), loaded));
                }
                uat_inner.handoff().unlock();
                core::mem::drop(uat_inner);

                for slot in (0..UAT_NUM_CTX).filter(|slot| stale & (1 << slot) != 0) {
                    mem::tlbi_asid(slot as u8);
                }
                if stale != 0 {
                    mem::sync();
                }
            }
        }
        core::mem::drop(binding);

        match retire {
            Some((table_base, loaded)) => {
                // SAFETY: `page_table` is taken exactly once, here, and not used afterwards.
                let table = unsafe { ManuallyDrop::take(&mut self.page_table) };
                self.uat_inner.retire(table_base, loaded, table);
            }
            // The hardware may keep walking a root it loaded from a slot before `Uat::revoke()`
            None if bound && self.uat_inner.revoked.load(Ordering::Acquire) => {}
            // SAFETY: `page_table` is dropped exactly once, here.
            None => unsafe { ManuallyDrop::drop(&mut self.page_table) },
        }
    }
}

impl Uat {
    /// Map a bootloader-preallocated memory region
    fn map_region(
        dev: &device::Device,
        name: &CStr,
        size: usize,
        cached: bool,
    ) -> Result<UatRegion> {
        let node = dev.fwnode().ok_or(EINVAL)?;
        let res = reserved_mem::Region::by_name(&node, name)?;
        let base = res.start();
        let res_size = res.size().try_into()?;

        if size > res_size {
            dev_err!(
                dev,
                "Region {} is too small (expected {}, got {})\n",
                name,
                size,
                res_size
            );
            return Err(ENOMEM);
        }

        let cache = if cached {
            CacheType::WriteBack
        } else {
            CacheType::WriteCombine
        };

        // SAFETY: `name` is a reserved-memory region the bootloader sets aside for the GPU
        // firmware. It is assumed not to be `reusable` or mapped elsewhere with another cache
        // attribute. It is plain memory, and the CPU accesses it only through this file.
        // FIXME: A `UatInner` that outlives unbind still drives this region while a rebound `Uat`
        // reinitializes it, so the requirement above does not hold across rebind. CPU accesses
        // stay atomic; the conflict is in the firmware protocol and needs rebind exclusion.
        let map = unsafe { MemRemap::new(base, res_size, cache) }.inspect_err(|_| {
            dev_err!(dev, "Failed to remap {} mem resource\n", name);
        })?;

        Ok(UatRegion { base, map })
    }

    /// Clears every TTB slot, including the kernel's, and invalidates all UAT TLBs.
    ///
    /// Only for a stopped firmware and GPU. Neither can use any address space afterwards, and a
    /// later `Uat::init()` waits for the firmware to announce itself again.
    pub(crate) fn detach_roots(&self) -> Result {
        let inner = self.inner.lock();
        let handoff = inner.handoff();
        handoff.lock()?;
        for ctx in inner.ttbs() {
            ctx.ttb0.store(0, Ordering::SeqCst);
            ctx.ttb1.store(0, Ordering::SeqCst);
        }
        handoff.magic_fw.store(0, Ordering::SeqCst);
        handoff.magic_ap.store(0, Ordering::SeqCst);
        handoff.unlock();
        core::mem::drop(inner);

        mem::tlbi_all();
        mem::sync();
        Ok(())
    }

    /// Returns the handoff words only the firmware writes, to detect firmware activity.
    pub(crate) fn firmware_handoff_state(&self) -> (u64, u8, u32, u32) {
        let inner = self.inner.lock();
        let handoff = inner.handoff();
        (
            handoff.magic_fw.load(Ordering::SeqCst),
            handoff.lock_fw.load(Ordering::SeqCst),
            handoff.turn.load(Ordering::SeqCst),
            handoff.cur_slot.load(Ordering::SeqCst),
        )
    }

    /// Clears the tables of every address space after a failed stop, while the firmware and GPU
    /// may still run. Zeroes the leaf entries and then the roots of the kernel tables, of every
    /// live user table, including one a later bind displaced from a loaded slot, and of retired
    /// tables, then every slot, and invalidates all UAT TLBs. No table that was in a slot is freed
    /// afterwards.
    ///
    /// This establishes only what the CPU stored and the TLBI it issued. That the UAT stops
    /// translating through these tables, and that no access or cache write-back is still in
    /// flight, is not verified. Firmware root entries outside the driver's ranges are untouched.
    ///
    /// # Safety
    ///
    /// Ioctls and firmware event handling, the only paths that map into a user table, must not run
    /// during this call.
    pub(crate) unsafe fn revoke(&self) -> Result {
        self.inner.revoked.store(true, Ordering::Release);
        let mut res = Ok(());

        for vm in [&self.kernel_vm, &self.kernel_lower_vm] {
            res = res.and(vm.inner.lock().data().page_table.revoke());
        }

        for &ttb in self.inner.user_roots.lock().iter() {
            // SAFETY: `VmInner::drop()` removes a root under this lock before it frees or retires
            // the table, and only dropping a table frees tables in it.
            res = res.and(unsafe {
                pgtable::revoke_user(ttb, pgtable::InputWidth::LEGACY, self.cfg.uat_oas)
            });
        }

        let mut retired = self.inner.retired.lock();
        for r in retired.iter_mut() {
            res = res.and(r._table.revoke());
        }

        // A slot names a root cleared above or the table of a dropping `Vm`, which maps nothing,
        // so the lock is not needed for safety
        let inner = self.inner.lock();
        let locked = inner.handoff().lock().is_ok();
        for ctx in inner.ttbs() {
            ctx.ttb0.store(0, Ordering::SeqCst);
            ctx.ttb1.store(0, Ordering::SeqCst);
        }
        if locked {
            inner.handoff().unlock();
        }
        core::mem::drop(inner);
        core::mem::drop(retired);

        mem::sync();
        mem::tlbi_all();
        mem::sync();
        res
    }

    /// Lets every page table, cached mapping and retained mapping be freed without the firmware.
    ///
    /// Only after `detach_roots()` succeeded on a stopped firmware and GPU.
    pub(crate) fn release(&self) {
        self.inner.released.store(true, Ordering::Release);
        self.inner.retired.lock().clear();
        let parked = core::mem::take(&mut *self.inner.parked.lock());
        core::mem::drop(parked);
    }

    /// Returns a reference to the global kernel (upper half) `Vm`
    pub(crate) fn kernel_vm(&self) -> &Vm {
        &self.kernel_vm
    }

    /// Returns a reference to the local kernel (lower half) `Vm`
    pub(crate) fn kernel_lower_vm(&self) -> &Vm {
        &self.kernel_lower_vm
    }

    #[cfg(CONFIG_DEV_COREDUMP)]
    pub(crate) fn dump_kernel_pages(&self) -> Result<KVVec<pgtable::DumpedPage>> {
        let mut vm = self.kernel_vm.inner.lock();
        vm.data().page_table.dump_pages(IOVA_KERN_FULL_RANGE)
    }

    /// Returns the base physical address of the TTBAT region.
    pub(crate) fn ttb_base(&self) -> u64 {
        let inner = self.inner.lock();

        inner.ttbs_rgn.base
    }

    /// Binds a `Vm` to a slot, preferring the last used one.
    pub(crate) fn bind(&self, vm: &Vm) -> Result<VmBind> {
        let mut binding = vm.binding.lock();

        if binding.binding.is_none() {
            assert_eq!(binding.active_users, 0);

            self.inner.reap();

            let isolation = module_parameters::robust_isolation.value() != 0;

            self.slots.set_limit(if isolation {
                NonZeroUsize::new(1)
            } else {
                None
            });

            let slot = self.slots.get(binding.bind_token)?;
            if slot.changed() {
                mod_pr_debug!("Vm Bind [{}]: bind_token={:?}\n", vm.id, slot.token(),);
                let idx = (slot.slot() as usize) + UAT_USER_CTX_START;
                let ttb = binding.ttb | TTBR_VALID | (idx as u64) << TTBR_ASID_SHIFT;

                let mut uat_inner = self.inner.lock();

                let ttb1 = if uat_inner.map_kernel_to_user {
                    uat_inner.kernel_ttb1 | TTBR_VALID | (idx as u64) << TTBR_ASID_SHIFT
                } else {
                    0
                };

                let ttbs = uat_inner.ttbs();
                uat_inner.handoff().lock()?;
                let cur = uat_inner.handoff().current_slot();
                if cur == Some(idx as u32) {
                    pr_err!(
                        "Vm::bind to slot {}, but it is currently in use by the ASC?\n",
                        idx
                    );
                }
                ttbs[idx].ttb0.store(ttb, Ordering::Release);
                ttbs[idx].ttb1.store(ttb1, Ordering::Release);
                binding.loaded = (binding.loaded & slot_bit(cur)) | table_slots(ttbs, binding.ttb);
                uat_inner.displaced = (uat_inner.displaced | 1 << idx) & slot_bit(cur);
                uat_inner.handoff().unlock();
                core::mem::drop(uat_inner);

                // Make sure all TLB entries from the previous owner of this ASID are gone
                mem::tlbi_asid(idx as u8);
                mem::sync();
            }

            binding.bind_token = Some(slot.token());
            binding.binding = Some(slot);
        }

        binding.active_users += 1;

        let slot = binding.binding.as_ref().unwrap().slot() + UAT_USER_CTX_START as u32;
        mod_pr_debug!("MMU: slot {} active users {}\n", slot, binding.active_users);
        Ok(VmBind(vm.clone(), slot))
    }

    /// Creates a new `Vm` linked to this UAT.
    pub(crate) fn new_vm(&self, id: u64, kernel_range: Range<u64>) -> Result<Vm> {
        let vm = Vm::new(
            &self.dev,
            self.inner.clone(),
            kernel_range,
            self.cfg,
            None,
            false,
            id,
        )?;
        let ttb = vm.ttb();
        self.inner.user_roots.lock().push(ttb, GFP_KERNEL)?;
        Ok(vm)
    }

    /// Creates the reference-counted inner data for a new `Uat` instance.
    #[inline(never)]
    fn make_inner(dev: &driver::AsahiDevice, link: Arc<driver::LiveLink>) -> Result<Arc<UatInner>> {
        let handoff_rgn = Self::map_region(
            crate::driver::parent_device(dev),
            c_str!("handoff"),
            HANDOFF_SIZE,
            true,
        )?;
        let ttbs_rgn = Self::map_region(
            crate::driver::parent_device(dev),
            c_str!("ttbs"),
            SLOTS_SIZE,
            true,
        )?;

        // SAFETY: The `Handoff` and TTBAT layouts match the firmware's view of these regions, and
        // firmware updates them only with coherent accesses matching their atomics.
        let flush = unsafe {
            ttbs_rgn.map.as_ref::<[SlotTTBS; UAT_NUM_CTX]>()?;
            handoff_rgn.map.as_ref::<Handoff>()?.flush.as_ptr()
        };

        dev_info!(dev.as_ref(), "MMU: Initializing kernel page table\n");

        Arc::pin_init(
            try_pin_init!(UatInner {
                handoff_flush <- pin_init::pin_init_array_from_fn(|i| {
                    new_mutex!(HandoffFlush(flush.wrapping_add(i)), "handoff_flush")
                }),
                shared <- new_mutex!(
                    UatShared {
                        kernel_ttb1: 0,
                        map_kernel_to_user: false,
                        displaced: 0,
                        handoff_rgn,
                        ttbs_rgn,
                    },
                    "uat_shared"
                ),
                retired <- new_mutex!(KVec::new(), "uat_retired"),
                parked <- new_mutex!(KVec::new(), "uat_parked"),
                user_roots <- new_mutex!(KVec::new(), "uat_user_roots"),
                released: AtomicBool::new(false),
                revoked: AtomicBool::new(false),
                link,
            }),
            GFP_KERNEL,
        )
    }

    /// Allocates a `Uat`; call `init()` after starting the coprocessor.
    #[inline(never)]
    pub(crate) fn new(
        dev: &driver::AsahiDevice,
        cfg: &'static hw::HwConfig,
        map_kernel_to_user: bool,
        link: Arc<driver::LiveLink>,
    ) -> Result<Self> {
        dev_info!(dev.as_ref(), "MMU: Initializing...\n");

        let inner = Self::make_inner(dev, link)?;

        let node = crate::driver::parent_device(dev).fwnode().ok_or(EINVAL)?;
        let res = reserved_mem::Region::by_name(&node, c_str!("pagetables"))?;
        let ttb1 = res.start();
        let ttb1size: usize = res.size().try_into()?;

        if ttb1size < PAGETABLES_SIZE {
            dev_err!(dev.as_ref(), "MMU: Pagetables region is too small\n");
            return Err(ENOMEM);
        }

        dev_info!(dev.as_ref(), "MMU: Creating kernel page tables\n");
        let kernel_lower_vm = Vm::new(dev, inner.clone(), IOVA_USER_RANGE, cfg, None, true, 1)?;
        let kernel_vm = Vm::new(
            dev,
            inner.clone(),
            IOVA_KERN_RANGE,
            cfg,
            Some(ttb1),
            true,
            0,
        )?;

        dev_info!(dev.as_ref(), "MMU: Kernel page tables created\n");

        let slots = slotalloc::SlotAllocator::new(
            UAT_USER_CTX as u32,
            (),
            |_inner, _slot| Some(SlotInner()),
            c_str!("Uat::SlotAllocator"),
            static_lock_class!(),
            static_lock_class!(),
        )?;

        let uat = Self {
            dev: dev.into(),
            cfg,
            kernel_vm: ManuallyDrop::new(kernel_vm),
            kernel_lower_vm: ManuallyDrop::new(kernel_lower_vm),
            roots_installed: false,
            inner,
            slots,
        };

        {
            let mut inner = uat.inner.lock();
            inner.map_kernel_to_user = map_kernel_to_user;
            inner.kernel_ttb1 = ttb1;
        }

        Ok(uat)
    }

    /// Initializes the firmware handoff and installs the kernel translation roots.
    pub(crate) fn init(&mut self) -> Result {
        let ttb0 = self.kernel_lower_vm.ttb();
        let inner = self.inner.lock();
        let ttb1 = inner.kernel_ttb1;

        inner.handoff().init()?;

        dev_info!(self.dev.as_ref(), "MMU: Initializing TTBs\n");

        inner.handoff().lock()?;

        let ttbs = inner.ttbs();

        ttbs[0].ttb0.store(ttb0 | TTBR_VALID, Ordering::SeqCst);
        ttbs[0].ttb1.store(ttb1 | TTBR_VALID, Ordering::SeqCst);

        for ctx in &ttbs[1..] {
            ctx.ttb0.store(0, Ordering::Relaxed);
            ctx.ttb1.store(0, Ordering::Relaxed);
        }

        inner.handoff().unlock();

        core::mem::drop(inner);
        self.roots_installed = true;

        dev_info!(self.dev.as_ref(), "MMU: initialized\n");

        Ok(())
    }
}

impl Drop for Uat {
    fn drop(&mut self) {
        if self.roots_installed {
            fence(Ordering::SeqCst);
            mem::tlbi_all();
            mem::sync();

            if !self.inner.released.load(Ordering::Acquire) {
                // The firmware may still walk the kernel tables through slot 0.
                dev_warn!(self.dev.as_ref(), "MMU: retaining kernel page tables\n");
                return;
            }
        }

        // SAFETY: The kernel VMs are dropped exactly once, here.
        unsafe {
            ManuallyDrop::drop(&mut self.kernel_vm);
            ManuallyDrop::drop(&mut self.kernel_lower_vm);
        }
    }
}
