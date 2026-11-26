// SPDX-License-Identifier: MIT

//! Where a kernel allocator maps the objects that back it.

use core::ops::Range;

use kernel::{
    device,
    prelude::*, //
};

use crate::{
    g18,
    gem,
    mmu, //
};

/// An address space for kernel objects that the firmware or the GPU can reach.
pub(crate) enum KernelSpace {
    Vm(mmu::Vm),
    /// The kernel window of a G18 firmware image that the bootloader installed.
    G18(g18::KernelWindowRef),
}

/// Keeps a kernel object mapped in its [`KernelSpace`].
///
/// Dropping it removes the mapping, except in a G18 window whose coprocessors may still run:
/// there the mapping and the object's pages stay for good.
pub(crate) enum KernelSpaceMapping {
    Vm(mmu::KernelMapping),
    G18(g18::WindowMapping),
}

impl From<&mmu::Vm> for KernelSpace {
    fn from(vm: &mmu::Vm) -> Self {
        KernelSpace::Vm(vm.clone())
    }
}

impl KernelSpace {
    /// Maps all of `obj` at `addr`.
    ///
    /// `dev` must be the parent of the DRM device that owns `obj`, in the same binding.
    pub(crate) fn map_at(
        &self,
        dev: &device::Device<device::Bound>,
        obj: &mut gem::ObjectRef,
        addr: u64,
        prot: mmu::Prot,
        guard: bool,
    ) -> Result<KernelSpaceMapping> {
        match self {
            KernelSpace::Vm(vm) => obj
                .map_at(dev, vm, addr, prot, guard)
                .map(KernelSpaceMapping::Vm),
            KernelSpace::G18(window) => window
                .map_at(dev, obj, addr, prot, guard)
                .map(KernelSpaceMapping::G18),
        }
    }

    /// Maps all of `obj` at a free address in `range` that is a multiple of `alignment`.
    ///
    /// `dev` must be the parent of the DRM device that owns `obj`, in the same binding.
    pub(crate) fn map_into_range(
        &self,
        dev: &device::Device<device::Bound>,
        obj: &mut gem::ObjectRef,
        range: Range<u64>,
        alignment: u64,
        prot: mmu::Prot,
        guard: bool,
    ) -> Result<KernelSpaceMapping> {
        match self {
            KernelSpace::Vm(vm) => obj
                .map_into_range(dev, vm, range, alignment, prot, guard)
                .map(KernelSpaceMapping::Vm),
            // The window has no address allocator of its own
            KernelSpace::G18(_) => Err(ENOTSUPP),
        }
    }
}

impl KernelSpaceMapping {
    /// Address of the start of the mapped object.
    pub(crate) fn iova(&self) -> u64 {
        match self {
            KernelSpaceMapping::Vm(mapping) => mapping.iova(),
            KernelSpaceMapping::G18(mapping) => mapping.iova(),
        }
    }
}
