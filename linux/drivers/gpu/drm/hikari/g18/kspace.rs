// SPDX-License-Identifier: MIT

//! Kernel GEM objects mapped in the [`KernelWindow`], for the kernel allocators.

use core::ops::Range;

use kernel::{
    device,
    drm::gem::shmem,
    io::PhysAddr,
    new_mutex,
    prelude::*,
    sync::{
        Arc,
        Mutex, //
    }, //
};

use crate::{
    driver::AsahiDevRef,
    gem,
    pgtable::{
        Prot,
        UAT_PGSZ, //
    },
};

use super::{
    context::GpuContext,
    kwindow::KernelWindow,
    sched::Mirror, //
};

/// Pins a GEM object's pages and keeps its DRM device alive.
struct Pin {
    // The object must be released before the device.
    _vmap: shmem::VMapOwned<gem::AsahiObject>,
    _dev: AsahiDevRef,
}

impl Pin {
    fn new(obj: &gem::ObjectRef) -> Result<Self> {
        Ok(Self {
            _vmap: obj.gem.owned_vmap()?,
            _dev: obj.gem.dev().into(),
        })
    }
}

/// The part of the kernel window whose objects the GPU also sees, at lower-half addresses.
#[derive(Clone)]
pub(crate) struct SchedulerSpace(Arc<Mutex<Mirror<Pin>>>);

impl SchedulerSpace {
    /// See [`Mirror::new()`].
    pub(crate) fn new(firmware: Range<u64>, gpu_base: u64) -> Result<Self> {
        Ok(Self(Arc::pin_init(
            new_mutex!(Mirror::new(firmware, gpu_base)?, "g18::SchedulerSpace"),
            GFP_KERNEL,
        )?))
    }

    pub(crate) fn firmware_range(&self) -> Range<u64> {
        self.0.lock().firmware_range()
    }

    pub(crate) fn gpu_range(&self) -> Range<u64> {
        self.0.lock().gpu_range()
    }

    /// See [`Mirror::power_on()`].
    pub(crate) fn power_on(&self) {
        self.0.lock().power_on();
    }

    /// See [`Mirror::power_off()`].
    ///
    /// # Safety
    ///
    /// As [`Mirror::power_off()`].
    pub(crate) unsafe fn power_off(&self) {
        // SAFETY: By the safety requirements of this function.
        unsafe { self.0.lock().power_off() };
    }

    /// Lets the GPU see every block that was allocated since the last call, through
    /// `context`. To be called after allocating and before a GPU address is used.
    ///
    /// # Safety
    ///
    /// As [`Mirror::sync()`].
    pub(crate) unsafe fn sync(&self, context: &mut GpuContext) -> Result {
        // SAFETY: The records own pins for their GEM segments; the caller guarantees GPU lifetime.
        unsafe { self.0.lock().sync(context) }
    }

    /// See [`Mirror::gpu_address()`].
    pub(crate) fn gpu_address(&self, firmware: u64, bytes: usize) -> Result<u64> {
        self.0.lock().gpu_address(firmware, bytes)
    }
}

/// A shared handle to the kernel window.
#[derive(Clone)]
pub(crate) struct KernelWindowRef {
    window: Arc<Mutex<KernelWindow>>,
    /// Where to record what is mapped through this handle, for the GPU to see it as well.
    scheduler: Option<SchedulerSpace>,
}

impl KernelWindowRef {
    pub(crate) fn new(window: KernelWindow) -> Result<Self> {
        Ok(Self {
            window: Arc::pin_init(new_mutex!(window, "g18::KernelWindow"), GFP_KERNEL)?,
            scheduler: None,
        })
    }

    /// A handle to the same window that records its mappings in `scheduler`.
    pub(crate) fn mirrored(&self, scheduler: &SchedulerSpace) -> Self {
        Self {
            window: self.window.clone(),
            scheduler: Some(scheduler.clone()),
        }
    }

    pub(crate) fn range(&self) -> Range<u64> {
        self.window.lock().range()
    }

    /// See [`KernelWindow::power_on()`].
    pub(crate) fn power_on(&self) {
        self.window.lock().power_on();
    }

    /// See [`KernelWindow::power_off()`].
    ///
    /// # Safety
    ///
    /// The GPU cluster is off and is not powered on again while the window exists.
    pub(crate) unsafe fn power_off(&self) {
        // SAFETY: By the safety requirements of this function.
        unsafe { self.window.lock().power_off() };
    }

    /// Maps all of `obj` at `addr`, with an unmapped page after it if `guard`.
    ///
    /// `dev` must be the parent of the DRM device that owns `obj`, in the same binding. The
    /// addresses that `dev` gives the object's pages must be their physical addresses.
    pub(crate) fn map_at(
        &self,
        dev: &device::Device<device::Bound>,
        obj: &mut gem::ObjectRef,
        addr: u64,
        prot: Prot,
        guard: bool,
    ) -> Result<WindowMapping> {
        let size = obj.size();
        let reserved = size + if guard { UAT_PGSZ } else { 0 };
        let pin = Pin::new(obj)?;
        let sgt = obj.gem.sg_table(dev)?;
        let range = addr..addr.checked_add(size as u64).ok_or(EINVAL)?;
        let mut segments = KVec::new();
        let mut left = size;
        for segment in sgt.iter() {
            let len = (segment.dma_len() as usize).min(left);
            if len == 0 {
                break;
            }
            segments.push((segment.dma_address() as PhysAddr, len), GFP_KERNEL)?;
            left -= len;
        }

        // The record of a mirrored block keeps the pages by a pin of its own
        let recorded = match &self.scheduler {
            Some(space) => {
                space.0.lock().prepare(&range)?;
                Some((space, Pin::new(obj)?))
            }
            None => None,
        };
        self.window
            .lock()
            .map(addr, size, reserved, segments.iter().copied(), prot)?;
        let mapping = WindowMapping {
            window: self.window.clone(),
            scheduler: self.scheduler.clone(),
            range: range.clone(),
            pin: Some(pin),
        };
        if let Some((space, pin)) = recorded {
            // No lock of the mirror is held when `mapping` is dropped on failure
            let added = space.0.lock().add(range, segments, pin);
            added?;
        }
        Ok(mapping)
    }
}

/// Keeps a kernel object mapped in the kernel window.
///
/// Dropping it unmaps the object and lets go of its pages only if the coprocessors cannot run.
/// Otherwise the mapping stays and the pages are never freed. If the GPU was shown the object
/// through a [`SchedulerSpace`], that keeps the pages by itself.
pub(crate) struct WindowMapping {
    window: Arc<Mutex<KernelWindow>>,
    /// Where the mapping is recorded for the GPU, if it is.
    scheduler: Option<SchedulerSpace>,
    range: Range<u64>,
    pin: Option<Pin>,
}

impl WindowMapping {
    pub(crate) fn iova(&self) -> u64 {
        self.range.start
    }
}

impl Drop for WindowMapping {
    fn drop(&mut self) {
        let Some(pin) = self.pin.take() else {
            return;
        };
        // A block the GPU was never shown must not be shown later, without its mapping
        let forgotten = self
            .scheduler
            .as_ref()
            .and_then(|space| space.0.lock().forget(&self.range));
        let released = self.window.lock().release(self.range.clone(), pin);
        // Unpinned outside the locks
        drop((forgotten, released));
    }
}
