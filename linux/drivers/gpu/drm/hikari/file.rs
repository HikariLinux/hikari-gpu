// SPDX-License-Identifier: GPL-2.0-only OR MIT
#![allow(clippy::unusual_byte_groupings)]

//! File implementation, which represents a single DRM client.
//!
//! This is in charge of managing the resources associated with one GPU client, including an
//! arbitrary number of submission queues and Vm objects, and reporting hardware/driver
//! information to userspace and accepting submissions.

use crate::debug::*;
use crate::driver::AsahiDevice;
use crate::{
    alloc,
    buffer,
    driver,
    g18,
    gem,
    mmu,
    module_parameters,
    queue,
    util::{
        align,
        align_down,
        gcd,
        AnyBitPattern,
        RangeExt,
        Reader, //
    }, //
};
use core::mem::MaybeUninit;
use core::ops::Deref;
use core::ops::Range;
use core::ptr::addr_of_mut;
use kernel::drm::gem::BaseObject;
use kernel::error::code::*;
use kernel::new_mutex;
use kernel::prelude::*;
use kernel::sync::{
    aref::ARef,
    Arc,
    Mutex, //
};
use kernel::time::NSEC_PER_SEC;
use kernel::uaccess::{
    UserPtr,
    UserSlice, //
};
use kernel::{
    device,
    dma_fence,
    drm,
    platform,
    uapi,
    xarray, //
};

const DEBUG_CLASS: DebugFlags = DebugFlags::File;

pub(crate) const MAX_COMMANDS_PER_SUBMISSION: u32 = 64;

/// A client instance of an `mmu::Vm` address space.
struct Vm {
    ualloc: Arc<Mutex<alloc::DefaultAllocator>>,
    ualloc_priv: Arc<Mutex<alloc::DefaultAllocator>>,
    vm: mmu::Vm,
    kernel_range: Range<u64>,
    _dummy_mapping: mmu::KernelMapping,
}

impl Drop for Vm {
    fn drop(&mut self) {
        // When the user Vm is dropped, unmap everything in the user range
        let left_range = VM_USER_RANGE.start..self.kernel_range.start;
        let right_range = self.kernel_range.end..VM_USER_RANGE.end;

        if !left_range.is_empty()
            && self
                .vm
                .unmap_range(left_range.start, left_range.range())
                .is_err()
        {
            pr_err!("Vm::Drop: vm.unmap_range() failed\n");
        }
        if !right_range.is_empty()
            && self
                .vm
                .unmap_range(right_range.start, right_range.range())
                .is_err()
        {
            pr_err!("Vm::Drop: vm.unmap_range() failed\n");
        }

        self.vm.bo_deferred_cleanup();
    }
}

/// Sync object from userspace.
pub(crate) struct SyncItem {
    pub(crate) syncobj: ARef<drm::syncobj::SyncObj>,
    pub(crate) fence: Option<ARef<dma_fence::Fence>>,
    pub(crate) chain_fence: Option<dma_fence::chain::ChainNode>,
    pub(crate) timeline_value: u64,
}

impl SyncItem {
    fn parse_one(file: &DrmFile, data: uapi::drm_asahi_sync, out: bool) -> Result<SyncItem> {
        match data.sync_type {
            uapi::drm_asahi_sync_type_DRM_ASAHI_SYNC_SYNCOBJ => {
                if data.timeline_value != 0 {
                    cls_pr_debug!(Errors, "Non-timeline sync object with a nonzero value\n");
                    return Err(EINVAL);
                }
                let syncobj = drm::syncobj::SyncObj::lookup_handle(file, data.handle)?;

                Ok(SyncItem {
                    fence: if out {
                        None
                    } else {
                        Some(syncobj.fence_get().ok_or_else(|| {
                            cls_pr_debug!(Errors, "Failed to get fence from sync object\n");
                            EINVAL
                        })?)
                    },
                    syncobj,
                    chain_fence: None,
                    timeline_value: data.timeline_value,
                })
            }
            uapi::drm_asahi_sync_type_DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ => {
                let syncobj = drm::syncobj::SyncObj::lookup_handle(file, data.handle)?;
                let fence = if out {
                    None
                } else {
                    let fence = syncobj.fence_get().ok_or_else(|| {
                        cls_pr_debug!(Errors, "Failed to get fence from timeline sync object\n");
                        EINVAL
                    })?;
                    dma_fence::chain::find_seqno(fence, data.timeline_value)?
                };

                Ok(SyncItem {
                    fence,
                    syncobj,
                    chain_fence: if out {
                        Some(dma_fence::chain::ChainNode::new()?)
                    } else {
                        None
                    },
                    timeline_value: data.timeline_value,
                })
            }
            _ => {
                cls_pr_debug!(Errors, "Invalid sync type {}\n", data.sync_type);
                Err(EINVAL)
            }
        }
    }

    fn parse_array(
        file: &DrmFile,
        ptr: u64,
        in_count: u32,
        out_count: u32,
    ) -> Result<KVec<SyncItem>> {
        let count = in_count.checked_add(out_count).ok_or(EINVAL)?;
        let mut vec = KVec::with_capacity(count as usize, GFP_KERNEL | __GFP_NOWARN)?;

        const STRIDE: usize = core::mem::size_of::<uapi::drm_asahi_sync>();
        let size = STRIDE * count as usize;

        // SAFETY: We only read this once, so there are no TOCTOU issues.
        let mut reader = UserSlice::new(UserPtr::from_addr(ptr as _), size).reader();

        for i in 0..count {
            let mut sync: MaybeUninit<uapi::drm_asahi_sync> = MaybeUninit::uninit();

            // SAFETY: The size of `sync` is STRIDE
            reader.read_raw(unsafe {
                core::slice::from_raw_parts_mut(sync.as_mut_ptr() as *mut MaybeUninit<u8>, STRIDE)
            })?;

            // SAFETY: All bit patterns in the struct are valid
            let sync = unsafe { sync.assume_init() };

            vec.push(SyncItem::parse_one(file, sync, i >= in_count)?, GFP_KERNEL)?;
        }

        Ok(vec)
    }
}

#[derive(Clone)]
pub(crate) enum Object {
    TimestampBuffer(Arc<mmu::KernelMapping>),
}

/// State associated with a client.
// #[pin_data]
pub(crate) struct File {
    id: u64,
    // #[pin]
    vms: xarray::XArray<Arc<Vm>>,
    // #[pin]
    queues: xarray::XArray<Arc<Mutex<KBox<dyn queue::Queue>>>>,
    // #[pin]
    objects: xarray::XArray<KBox<Object>>,
    /// Set for the one client of a G18 device, which uses none of the fields above.
    g18: Option<Arc<g18::UserHub>>,
}

/// Convenience type alias for our DRM `File` type.
pub(crate) type DrmFile = drm::File<File>;

/// Our DRM device, registered for the duration of an ioctl.
type RegisteredDevice = drm::Device<driver::AsahiDriver, drm::Registered>;

/// Registration data passed to ioctls.
type RegistrationData<'a> = <driver::AsahiDriver as drm::Driver>::RegistrationData<'a>;

/// Returns the parent of `dev`, which stays bound while `dev` is registered.
fn bound_parent(dev: &RegisteredDevice) -> &device::Device<device::Bound> {
    let pdev: &platform::Device<device::Bound> = dev.as_ref();
    pdev.as_ref()
}

/// Available VM range for the user
const VM_USER_RANGE: Range<u64> = mmu::IOVA_USER_USABLE_RANGE;

/// Minimum reserved AS for kernel mappings
const VM_KERNEL_MIN_SIZE: u64 = 0x20000000;

impl drm::file::DriverFile for File {
    type Driver = driver::AsahiDriver;

    /// Create a new `File` instance for a fresh client.
    fn open(device: &AsahiDevice) -> Result<Pin<KBox<Self>>> {
        debug::update_debug_flags();

        if !device.user_submissions {
            return Err(ENODEV);
        }

        let id = device.ids.file.next();

        let g18 = device.g18.clone();
        if let Some(hub) = &g18 {
            hub.open(id)?;
        }

        mod_dev_dbg!(device, "[File {}]: DRM device opened\n", id);
        match KBox::pin_init(File::new(id, g18.clone()), GFP_KERNEL) {
            Ok(file) => Ok(file),
            Err(e) => {
                if let Some(hub) = &g18 {
                    hub.close(id);
                }
                Err(e.into())
            }
        }
    }
}

// SAFETY: All bit patterns are valid by construction.
unsafe impl AnyBitPattern for uapi::drm_asahi_gem_bind_op {}

impl File {
    fn new(id: u64, g18: Option<Arc<g18::UserHub>>) -> impl PinInit<Self, Error> {
        unsafe {
            pin_init::pin_init_from_closure(move |slot: *mut Self| {
                pin_init::raw_init(
                    addr_of_mut!((*slot).vms),
                    xarray::XArray::<Arc<Vm>>::new(xarray::AllocKind::Alloc1),
                );
                pin_init::raw_init(
                    addr_of_mut!((*slot).queues),
                    xarray::XArray::<Arc<Mutex<KBox<dyn queue::Queue>>>>::new(
                        xarray::AllocKind::Alloc1,
                    ),
                );
                pin_init::raw_init(
                    addr_of_mut!((*slot).objects),
                    xarray::XArray::<KBox<Object>>::new(xarray::AllocKind::Alloc1),
                );

                (*slot).id = id;
                addr_of_mut!((*slot).g18).write(g18);
                Ok(())
            })
        }
    }

    fn vms(self: Pin<&Self>) -> Pin<&xarray::XArray<Arc<Vm>>> {
        // SAFETY: Structural pinned projection for vms.
        // We never move out of this field.
        unsafe { self.map_unchecked(|s| &s.vms) }
    }

    #[allow(clippy::type_complexity)]
    fn queues(self: Pin<&Self>) -> Pin<&xarray::XArray<Arc<Mutex<KBox<dyn queue::Queue>>>>> {
        // SAFETY: Structural pinned projection for queues.
        // We never move out of this field.
        unsafe { self.map_unchecked(|s| &s.queues) }
    }

    fn objects(self: Pin<&Self>) -> Pin<&xarray::XArray<KBox<Object>>> {
        // SAFETY: Structural pinned projection for objects.
        // We never move out of this field.
        unsafe { self.map_unchecked(|s| &s.objects) }
    }

    /// IOCTL: get_param: Get a driver parameter value.
    pub(crate) fn get_params(
        device: &RegisteredDevice,
        reg: &RegistrationData<'_>,
        data: &mut uapi::drm_asahi_get_params,
        file: &DrmFile,
    ) -> Result<u32> {
        mod_dev_dbg!(device, "[File {}]: IOCTL: get_params\n", file.inner().id);

        if let Some(hub) = file.inner().g18.as_ref() {
            if data.param_group != 0 || data.pad != 0 {
                return Err(EINVAL);
            }
            let params = hub.params(file.inner().id)?;
            let size =
                core::mem::size_of::<uapi::drm_asahi_params_global>().min(data.size.try_into()?);
            let mut writer = UserSlice::new(UserPtr::from_addr(data.pointer as _), size).writer();
            // SAFETY: `size` is at most the size of `params`, which has no padding.
            writer.write_slice(unsafe {
                core::slice::from_raw_parts(&params as *const _ as *const u8, size)
            })?;
            return Ok(0);
        }

        let gpu = reg.gpu()?;

        if data.param_group != 0 || data.pad != 0 {
            cls_pr_debug!(Errors, "get_params: Invalid arguments\n");
            return Err(EINVAL);
        }

        if gpu.is_crashed() {
            return Err(ENODEV);
        }

        let mut params = uapi::drm_asahi_params_global {
            features: 0,

            gpu_generation: gpu.get_dyncfg().id.gpu_gen as u32,
            gpu_variant: gpu.get_dyncfg().id.gpu_variant as u32,
            gpu_revision: gpu.get_dyncfg().id.gpu_rev as u32,
            chip_id: gpu.get_cfg().chip_id,

            num_dies: gpu.get_cfg().num_dies,
            num_clusters_total: gpu.get_dyncfg().id.num_clusters,
            num_cores_per_cluster: gpu.get_dyncfg().id.num_cores,
            core_masks: [0; uapi::DRM_ASAHI_MAX_CLUSTERS as usize],

            vm_start: VM_USER_RANGE.start,
            vm_end: VM_USER_RANGE.end,
            vm_kernel_min_size: VM_KERNEL_MIN_SIZE,

            max_commands_per_submission: MAX_COMMANDS_PER_SUBMISSION,
            max_attachments: crate::microseq::MAX_ATTACHMENTS as u32,
            max_frequency_khz: gpu.get_dyncfg().pwr.max_frequency_khz(),

            command_timestamp_frequency_hz: 1_000_000_000, // User timestamps always in nanoseconds
        };

        for (i, mask) in gpu.get_dyncfg().id.core_masks.iter().enumerate() {
            *(params.core_masks.get_mut(i).ok_or(EIO)?) = (*mask).into();
        }

        if module_parameters::fault_control.value() == 0xb {
            params.features |= uapi::drm_asahi_feature_DRM_ASAHI_FEATURE_SOFT_FAULTS as u64;
        }

        let size = core::mem::size_of::<uapi::drm_asahi_params_global>().min(data.size.try_into()?);

        // SAFETY: We only write to this userptr once, so there are no TOCTOU issues.
        let mut params_writer =
            UserSlice::new(UserPtr::from_addr(data.pointer as _), size).writer();

        // SAFETY: `size` is at most the sizeof of `params`
        params_writer.write_slice(unsafe {
            core::slice::from_raw_parts(&params as *const _ as *const u8, size)
        })?;

        Ok(0)
    }

    /// IOCTL: vm_create: Create a new `Vm`.
    pub(crate) fn vm_create(
        device: &RegisteredDevice,
        reg: &RegistrationData<'_>,
        data: &mut uapi::drm_asahi_vm_create,
        file: &DrmFile,
    ) -> Result<u32> {
        if let Some(hub) = file.inner().g18.as_ref() {
            hub.vm_create(file.inner().id, data)?;
            return Ok(0);
        }

        let kernel_range = data.kernel_start..data.kernel_end;

        // Validate requested kernel range
        if !VM_USER_RANGE.is_superset(kernel_range.clone())
            || kernel_range.range() < VM_KERNEL_MIN_SIZE
            || kernel_range.start & (mmu::UAT_PGMSK as u64) != 0
            || kernel_range.end & (mmu::UAT_PGMSK as u64) != 0
        {
            cls_pr_debug!(Errors, "vm_create: Invalid kernel range\n");
            return Err(EINVAL);
        }

        // Align to buffer::PAGE_SIZE so the allocators are happy
        let kernel_range = align(kernel_range.start, buffer::PAGE_SIZE as u64)
            ..align_down(kernel_range.end, buffer::PAGE_SIZE as u64);

        let kernel_half_size = align_down(kernel_range.range() >> 1, buffer::PAGE_SIZE as u64);
        let kernel_gpu_range = kernel_range.start..(kernel_range.start + kernel_half_size);
        let kernel_gpufw_range = kernel_gpu_range.end..kernel_range.end;

        let gpu = reg.gpu()?;
        let file_id = file.inner().id;
        let vm = gpu.new_vm(kernel_range.clone())?;

        let vm_xa = file.inner().vms();
        let resv = vm_xa.lock().reserve_limit(1..=u32::MAX, GFP_KERNEL)?;
        let id: u32 = resv.index().try_into()?;

        mod_dev_dbg!(device, "[File {} VM {}]: VM Create\n", file_id, id);
        mod_dev_dbg!(
            device,
            "[File {} VM {}]: Creating allocators\n",
            file_id,
            id
        );
        let ualloc = Arc::pin_init(
            new_mutex!(alloc::DefaultAllocator::new(
                device,
                &vm,
                kernel_gpu_range,
                buffer::PAGE_SIZE,
                mmu::PROT_GPU_SHARED_RW,
                512 * 1024,
                true,
                fmt!("File {} VM {} GPU Shared", file_id, id),
                false,
            )?),
            GFP_KERNEL,
        )?;
        let ualloc_priv = Arc::pin_init(
            new_mutex!(alloc::DefaultAllocator::new(
                device,
                &vm,
                kernel_gpufw_range,
                buffer::PAGE_SIZE,
                mmu::PROT_GPU_FW_PRIV_RW,
                64 * 1024,
                true,
                fmt!("File {} VM {} GPU FW Private", file_id, id),
                false,
            )?),
            GFP_KERNEL,
        )?;

        mod_dev_dbg!(
            device,
            "[File {} VM {}]: Creating dummy object\n",
            file_id,
            id
        );
        let mut dummy_obj = gem::new_kernel_object(device, 0x4000)?;
        dummy_obj.fill(0)?;
        let dummy_mapping = dummy_obj.map_at(
            bound_parent(device),
            &vm,
            mmu::IOVA_UNK_PAGE,
            mmu::PROT_GPU_SHARED_RW,
            true,
        )?;

        mod_dev_dbg!(device, "[File {} VM {}]: VM created\n", file_id, id);
        resv.fill(Arc::new(
            Vm {
                ualloc,
                ualloc_priv,
                vm,
                kernel_range,
                _dummy_mapping: dummy_mapping,
            },
            GFP_KERNEL,
        )?)?;

        data.vm_id = id;

        Ok(0)
    }

    /// IOCTL: vm_destroy: Destroy a `Vm`.
    pub(crate) fn vm_destroy(
        _device: &RegisteredDevice,
        _reg: &RegistrationData<'_>,
        data: &mut uapi::drm_asahi_vm_destroy,
        file: &DrmFile,
    ) -> Result<u32> {
        if let Some(hub) = file.inner().g18.as_ref() {
            hub.vm_destroy(file.inner().id, data)?;
            return Ok(0);
        }

        let vm = file.inner().vms().lock().remove(data.vm_id as usize);
        if vm.is_none() {
            Err(ENOENT)
        } else {
            Ok(0)
        }
    }

    /// IOCTL: gem_create: Create a new GEM object.
    pub(crate) fn gem_create(
        device: &RegisteredDevice,
        _reg: &RegistrationData<'_>,
        data: &mut uapi::drm_asahi_gem_create,
        file: &DrmFile,
    ) -> Result<u32> {
        mod_dev_dbg!(
            device,
            "[File {}]: IOCTL: gem_create size={:#x?}\n",
            file.inner().id,
            data.size
        );

        if (data.flags
            & !(uapi::drm_asahi_gem_flags_DRM_ASAHI_GEM_WRITEBACK
                | uapi::drm_asahi_gem_flags_DRM_ASAHI_GEM_VM_PRIVATE))
            != 0
            || (data.flags & uapi::drm_asahi_gem_flags_DRM_ASAHI_GEM_VM_PRIVATE == 0
                && data.vm_id != 0)
        {
            cls_pr_debug!(Errors, "gem_create: Invalid arguments\n");
            return Err(EINVAL);
        }

        // On G18, validate vm_id for VM_PRIVATE BOs; per-session binding tracking handles isolation.
        let g18_private = file.inner().g18.is_some()
            && data.flags & uapi::drm_asahi_gem_flags_DRM_ASAHI_GEM_VM_PRIVATE != 0;
        if let Some(hub) = file.inner().g18.as_ref() {
            if g18_private {
                hub.check_vm(file.inner().id, data.vm_id)?;
            }
        }

        let resv_gem;
        let resv_obj = if !g18_private
            && data.flags & uapi::drm_asahi_gem_flags_DRM_ASAHI_GEM_VM_PRIVATE != 0
        {
            resv_gem = file
                .inner()
                .vms()
                .lock()
                .get(data.vm_id.try_into()?)
                .ok_or(ENOENT)?
                .vm
                .get_resv_obj();
            Some(resv_gem.deref())
        } else {
            None
        };

        let gem_flags = if g18_private {
            data.flags & !uapi::drm_asahi_gem_flags_DRM_ASAHI_GEM_VM_PRIVATE
        } else {
            data.flags
        };
        let gem = gem::new_object(device, data.size.try_into()?, gem_flags, resv_obj)?;

        let handle = gem.create_handle(file)?;
        data.handle = handle;

        mod_dev_dbg!(
            device,
            "[File {}]: IOCTL: gem_create size={:#x} handle={:#x?}\n",
            file.inner().id,
            data.size,
            data.handle
        );

        Ok(0)
    }

    /// IOCTL: gem_mmap_offset: Assign an mmap offset to a GEM object.
    pub(crate) fn gem_mmap_offset(
        device: &RegisteredDevice,
        _reg: &RegistrationData<'_>,
        data: &mut uapi::drm_asahi_gem_mmap_offset,
        file: &DrmFile,
    ) -> Result<u32> {
        mod_dev_dbg!(
            device,
            "[File {}]: IOCTL: gem_mmap_offset handle={:#x?}\n",
            file.inner().id,
            data.handle
        );

        if data.flags != 0 {
            cls_pr_debug!(Errors, "gem_mmap_offset: Unexpected flags\n");
            return Err(EINVAL);
        }

        let gem = gem::Object::lookup_handle(file, data.handle)?;
        data.offset = gem.create_mmap_offset()?;
        Ok(0)
    }

    /// IOCTL: vm_bind: Map or unmap memory into a Vm.
    pub(crate) fn vm_bind(
        device: &RegisteredDevice,
        _reg: &RegistrationData<'_>,
        data: &mut uapi::drm_asahi_vm_bind,
        file: &DrmFile,
    ) -> Result<u32> {
        mod_dev_dbg!(
            device,
            "[File {} VM {}]: IOCTL: vm_bind\n",
            file.inner().id,
            data.vm_id,
        );

        if data.stride == 0 || data.pad != 0 {
            cls_pr_debug!(Errors, "vm_bind: Unexpected headers\n");
            return Err(EINVAL);
        }

        if data.num_binds == 0 {
            return Ok(0);
        }

        let mut vec = KVec::new();
        let size = data.stride.checked_mul(data.num_binds).ok_or(EINVAL)? as usize;
        let reader = UserSlice::new(UserPtr::from_addr(data.userptr as _), size).reader();
        reader.read_all(&mut vec, GFP_KERNEL | __GFP_NOWARN)?;
        let mut reader = Reader::new(&vec);
        let dev = bound_parent(device);

        if let Some(hub) = file.inner().g18.as_ref() {
            for _i in 0..data.num_binds {
                let bind: uapi::drm_asahi_gem_bind_op = reader.read_sized(data.stride as usize)?;
                hub.vm_bind(dev, file, file.inner().id, data.vm_id, &bind)?;
            }
            return Ok(0);
        }

        let file_vm: Arc<Vm> = file
            .inner()
            .vms()
            .lock()
            .get(data.vm_id.try_into()?)
            .ok_or(ENOENT)?
            .into();

        for _i in 0..data.num_binds {
            let bind: uapi::drm_asahi_gem_bind_op = reader.read_sized(data.stride as usize)?;
            Self::do_gem_bind_unbind(dev, &file_vm, &bind, file)?;
        }

        Ok(0)
    }

    fn do_gem_bind_unbind(
        dev: &device::Device<device::Bound>,
        file_vm: &Vm,
        data: &uapi::drm_asahi_gem_bind_op,
        file: &DrmFile,
    ) -> Result<u32> {
        if (data.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_UNBIND) != 0 {
            Self::do_gem_unbind(file_vm, data)
        } else {
            Self::do_gem_bind(dev, file_vm, data, file)
        }
    }

    fn do_gem_bind(
        dev: &device::Device<device::Bound>,
        file_vm: &Vm,
        data: &uapi::drm_asahi_gem_bind_op,
        file: &DrmFile,
    ) -> Result<u32> {
        if (data.addr | data.range | data.offset) as usize & mmu::UAT_PGMSK != 0 {
            cls_pr_debug!(
                Errors,
                "gem_bind: Addr/range/offset not page aligned: {:#x} {:#x}\n",
                data.addr,
                data.range
            );
            return Err(EINVAL); // Must be page aligned
        }

        if (data.flags
            & !(uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_READ
                | uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_WRITE
                | uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_SINGLE_PAGE))
            != 0
        {
            cls_pr_debug!(Errors, "gem_bind: Invalid flags {:#x}\n", data.flags);
            return Err(EINVAL);
        }

        let single_page = data.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_SINGLE_PAGE != 0;

        let bo = gem::Object::lookup_handle(file, data.handle)?;

        let start = data.addr;
        let end = data.addr.checked_add(data.range).ok_or(EINVAL)?;
        let range = start..end;

        let bo_accessed_size = if single_page {
            mmu::UAT_PGMSK as u64
        } else {
            data.range
        };
        let end_off = data.offset.checked_add(bo_accessed_size).ok_or(EINVAL)?;
        if end_off as usize > bo.size() {
            return Err(EINVAL);
        }

        if !VM_USER_RANGE.is_superset(range.clone()) {
            cls_pr_debug!(
                Errors,
                "gem_bind: Invalid map range {:#x}..{:#x} (not contained in user range)\n",
                start,
                end
            );
            return Err(EINVAL); // Invalid map range
        }

        let prot = if data.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_READ != 0 {
            if data.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_WRITE != 0 {
                mmu::PROT_GPU_SHARED_RW
            } else {
                mmu::PROT_GPU_SHARED_RO
            }
        } else if data.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_WRITE != 0 {
            mmu::PROT_GPU_SHARED_WO
        } else {
            cls_pr_debug!(
                Errors,
                "gem_bind: Must specify read or write (flags: {:#x})\n",
                data.flags
            );
            return Err(EINVAL); // Must specify one of DRM_ASAHI_BIND_{READ,WRITE}
        };

        if file_vm.kernel_range.overlaps(range) {
            cls_pr_debug!(
                Errors,
                "gem_bind: Invalid map range {:#x}..{:#x} (intrudes in kernel range)\n",
                start,
                end
            );
            return Err(EINVAL);
        }

        file_vm.vm.bind_object(
            dev,
            &bo,
            data.addr,
            data.range,
            data.offset,
            prot,
            single_page,
        )?;

        file_vm.vm.bo_deferred_cleanup();

        Ok(0)
    }

    fn do_gem_unbind(file_vm: &Vm, data: &uapi::drm_asahi_gem_bind_op) -> Result<u32> {
        if data.offset != 0
            || data.flags != uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_UNBIND
            || data.handle != 0
        {
            cls_pr_debug!(Errors, "gem_unbind: offset/flags/handle not zero\n");
            return Err(EINVAL);
        }

        if (data.addr | data.range) as usize & mmu::UAT_PGMSK != 0 {
            cls_pr_debug!(
                Errors,
                "gem_bind: Addr/range/offset not page aligned: {:#x} {:#x}\n",
                data.addr,
                data.range
            );
            return Err(EINVAL); // Must be page aligned
        }

        let start = data.addr;
        let end = data.addr.checked_add(data.range).ok_or(EINVAL)?;
        let range = start..end;

        if !VM_USER_RANGE.is_superset(range.clone()) {
            cls_pr_debug!(
                Errors,
                "gem_bind: Invalid unmap range {:#x}..{:#x} (not contained in user range)\n",
                start,
                end
            );
            return Err(EINVAL); // Invalid map range
        }

        if file_vm.kernel_range.overlaps(range.clone()) {
            cls_pr_debug!(
                Errors,
                "gem_bind: Invalid unmap range {:#x}..{:#x} (intrudes in kernel range)\n",
                start,
                end
            );
            return Err(EINVAL);
        }

        file_vm.vm.unmap_range(range.start, range.range())?;

        file_vm.vm.bo_deferred_cleanup();

        Ok(0)
    }

    pub(crate) fn unbind_gem_object(file: &DrmFile, bo: &gem::Object) -> Result {
        if let Some(hub) = file.inner().g18.as_ref() {
            return hub.unbind_gem_object(file.inner().id, bo);
        }
        // TODO: use iter()
        let mut index = 0;
        loop {
            let vms = file.inner().vms();
            let guard = vms.lock();
            let item = guard.find(index, usize::MAX);
            match item {
                Some((idx, file_vm)) => {
                    // Clone since we can't hold the xarray spinlock while
                    // calling drop_mappings()
                    let vm = file_vm.vm.clone();
                    core::mem::drop(guard);
                    vm.drop_mappings(bo)?;
                    if idx == usize::MAX {
                        break;
                    }
                    index = idx + 1;
                }
                None => break,
            }
        }
        Ok(())
    }

    /// IOCTL: gem_bind_object: Map or unmap a GEM object as a special object.
    pub(crate) fn gem_bind_object(
        device: &RegisteredDevice,
        reg: &RegistrationData<'_>,
        data: &mut uapi::drm_asahi_gem_bind_object,
        file: &DrmFile,
    ) -> Result<u32> {
        mod_dev_dbg!(
            device,
            "[File {} VM {}]: IOCTL: gem_bind_object op={:?} handle={:#x?} flags={:#x?} {:#x?}:{:#x?} object_handle={:#x?}\n",
            file.inner().id,
            data.vm_id,
            data.op,
            data.handle,
            data.flags,
            data.offset,
            data.range,
            data.object_handle
        );

        if data.pad != 0 {
            cls_pr_debug!(Errors, "gem_bind_object: Unexpected pad\n");
            return Err(EINVAL);
        }

        if let Some(hub) = file.inner().g18.as_ref() {
            hub.bind_object(file, file.inner().id, data)?;
            return Ok(0);
        }

        if data.vm_id != 0 {
            cls_pr_debug!(Errors, "gem_bind_object: Unexpected vm_id\n");
            return Err(EINVAL);
        }

        match data.op {
            uapi::drm_asahi_bind_object_op_DRM_ASAHI_BIND_OBJECT_OP_BIND => {
                Self::do_gem_bind_object(device, reg, data, file)
            }
            uapi::drm_asahi_bind_object_op_DRM_ASAHI_BIND_OBJECT_OP_UNBIND => {
                Self::do_gem_unbind_object(device, data, file)
            }
            _ => {
                cls_pr_debug!(Errors, "gem_bind_object: Invalid op {}\n", data.op);
                Err(EINVAL)
            }
        }
    }

    pub(crate) fn do_gem_bind_object(
        device: &RegisteredDevice,
        reg: &RegistrationData<'_>,
        data: &mut uapi::drm_asahi_gem_bind_object,
        file: &DrmFile,
    ) -> Result<u32> {
        if (data.range | data.offset) as usize & mmu::UAT_PGMSK != 0 {
            cls_pr_debug!(
                Errors,
                "gem_bind_object: Range/offset not page aligned: {:#x} {:#x}\n",
                data.range,
                data.offset
            );
            return Err(EINVAL); // Must be page aligned
        }

        if data.flags != uapi::drm_asahi_bind_object_flags_DRM_ASAHI_BIND_OBJECT_USAGE_TIMESTAMPS {
            cls_pr_debug!(Errors, "gem_bind_object: Invalid flags {:#x}\n", data.flags);
            return Err(EINVAL);
        }

        let offset = data.offset.try_into()?;
        let end_offset = data
            .offset
            .checked_add(data.range)
            .ok_or(EINVAL)?
            .try_into()?;
        let bo = gem::ObjectRef::new(gem::Object::lookup_handle(file, data.handle)?);

        let mapping = Arc::new(
            reg.gpu()?
                .map_timestamp_buffer(bound_parent(device), bo, offset..end_offset)?,
            GFP_KERNEL,
        )?;
        let obj = KBox::new(Object::TimestampBuffer(mapping), GFP_KERNEL)?;
        // A rejected object may drop the last mapping reference, which sleeps, so drop it unlocked.
        let handle = file
            .inner()
            .objects()
            .lock()
            .insert_limit(1..=u32::MAX, obj, GFP_KERNEL);
        let handle = handle? as u64;

        data.object_handle = handle as u32;
        Ok(0)
    }

    pub(crate) fn do_gem_unbind_object(
        _device: &AsahiDevice,
        data: &mut uapi::drm_asahi_gem_bind_object,
        file: &DrmFile,
    ) -> Result<u32> {
        if data.range != 0 || data.offset != 0 {
            cls_pr_debug!(
                Errors,
                "gem_unbind_object: Range/offset not zero: {:#x} {:#x}\n",
                data.range,
                data.offset
            );
            return Err(EINVAL);
        }

        if data.flags != 0 {
            cls_pr_debug!(
                Errors,
                "gem_unbind_object: Invalid flags {:#x}\n",
                data.flags
            );
            return Err(EINVAL);
        }

        if data.handle != 0 {
            cls_pr_debug!(
                Errors,
                "gem_unbind_object: Invalid handle {}\n",
                data.handle
            );
            return Err(EINVAL);
        }

        let object = file
            .inner()
            .objects()
            .lock()
            .remove(data.object_handle as usize);
        if object.is_none() {
            Err(ENOENT)
        } else {
            Ok(0)
        }
    }

    /// IOCTL: queue_create: Create a new command submission queue of a given type.
    pub(crate) fn queue_create(
        device: &RegisteredDevice,
        reg: &RegistrationData<'_>,
        data: &mut uapi::drm_asahi_queue_create,
        file: &DrmFile,
    ) -> Result<u32> {
        let file_id = file.inner().id;

        mod_dev_dbg!(
            device,
            "[File {} VM {}]: Creating queue prio={:?} flags={:#x?}\n",
            file_id,
            data.vm_id,
            data.priority,
            data.flags,
        );

        if let Some(hub) = file.inner().g18.as_ref() {
            hub.queue_create(file_id, data)?;
            return Ok(0);
        }

        if data.flags != 0 || data.priority > uapi::drm_asahi_priority_DRM_ASAHI_PRIORITY_REALTIME {
            cls_pr_debug!(Errors, "queue_create: Invalid arguments\n");
            return Err(EINVAL);
        }

        // TODO: Allow with CAP_SYS_NICE
        if data.priority >= uapi::drm_asahi_priority_DRM_ASAHI_PRIORITY_HIGH {
            cls_pr_debug!(Errors, "queue_create: Invalid priority\n");
            return Err(EINVAL);
        }

        let queues_xa = file.inner().queues();
        let resv = queues_xa.lock().reserve_limit(1..=u32::MAX, GFP_KERNEL)?;
        let vms_xa = file.inner().vms();
        let guard = vms_xa.lock();
        let file_vm = guard.get(data.vm_id.try_into()?).ok_or(ENOENT)?;
        let vm = file_vm.vm.clone();
        let ualloc = file_vm.ualloc.clone();
        let ualloc_priv = file_vm.ualloc_priv.clone();
        // Drop the vms lock eagerly
        let _ = file_vm;
        core::mem::drop(guard);

        reg.link.publish(device);
        let queue = reg.gpu()?.clone().new_queue(
            bound_parent(device),
            vm,
            ualloc,
            ualloc_priv,
            // TODO: Plumb deeper the enum
            uapi::drm_asahi_priority_DRM_ASAHI_PRIORITY_REALTIME - data.priority,
            data.usc_exec_base,
        )?;

        data.queue_id = resv.index().try_into()?;
        resv.fill(Arc::pin_init(new_mutex!(queue), GFP_KERNEL)?)?;

        Ok(0)
    }

    /// IOCTL: queue_destroy: Destroy a command submission queue.
    pub(crate) fn queue_destroy(
        device: &RegisteredDevice,
        reg: &RegistrationData<'_>,
        data: &mut uapi::drm_asahi_queue_destroy,
        file: &DrmFile,
    ) -> Result<u32> {
        if let Some(hub) = file.inner().g18.as_ref() {
            hub.queue_destroy(file.inner().id, data)?;
            return Ok(0);
        }

        reg.link.publish(device);

        // grab the queue so the xarray spinlock is dropped first
        let queue = file.inner().queues().lock().remove(data.queue_id as usize);
        if queue.is_none() {
            Err(ENOENT)
        } else {
            Ok(0)
        }
    }

    /// IOCTL: submit: Submit GPU work to a command submission queue.
    pub(crate) fn submit(
        device: &RegisteredDevice,
        reg: &RegistrationData<'_>,
        data: &mut uapi::drm_asahi_submit,
        file: &DrmFile,
    ) -> Result<u32> {
        debug::update_debug_flags();

        if data.flags != 0 || data.pad != 0 {
            cls_pr_debug!(Errors, "submit: Invalid arguments\n");
            return Err(EINVAL);
        }

        if let Some(hub) = file.inner().g18.as_ref() {
            // Bounded before anything is copied: one command, and few sync objects
            if data.cmdbuf_size as usize > g18::UserHub::CMDBUF_MAX
                || data.in_sync_count > g18::UserHub::SYNCS_MAX
                || data.out_sync_count > g18::UserHub::SYNCS_MAX
            {
                return Err(EINVAL);
            }
            let syncs =
                SyncItem::parse_array(file, data.syncs, data.in_sync_count, data.out_sync_count)?;
            let mut cmdbuf = KVec::new();
            let reader = UserSlice::new(
                UserPtr::from_addr(data.cmdbuf as _),
                data.cmdbuf_size as usize,
            )
            .reader();
            reader.read_all(&mut cmdbuf, GFP_KERNEL | __GFP_NOWARN)?;
            hub.submit(
                bound_parent(device),
                reg,
                file.inner().id,
                data.queue_id,
                syncs,
                data.in_sync_count as usize,
                &cmdbuf,
            )?;
            return Ok(0);
        }

        reg.link.publish(device);
        let gpu = reg.gpu()?;
        gpu.update_globals();

        // Upgrade to Arc<T> to drop the XArray lock early
        let queue: Arc<Mutex<KBox<dyn queue::Queue>>> = file
            .inner()
            .queues()
            .lock()
            .get(data.queue_id.try_into()?)
            .ok_or(ENOENT)?
            .into();

        let id = gpu.ids().submission.next();
        mod_dev_dbg!(
            device,
            "[File {} Queue {}]: IOCTL: submit (submission ID: {})\n",
            file.inner().id,
            data.queue_id,
            id
        );

        mod_dev_dbg!(
            device,
            "[File {} Queue {}]: IOCTL: submit({}): Parsing syncs\n",
            file.inner().id,
            data.queue_id,
            id
        );
        let syncs =
            SyncItem::parse_array(file, data.syncs, data.in_sync_count, data.out_sync_count)?;

        mod_dev_dbg!(
            device,
            "[File {} Queue {}]: IOCTL: submit({}): Parsing commands\n",
            file.inner().id,
            data.queue_id,
            id
        );

        let mut vec = KVec::new();

        // Copy the command buffer into the kernel. Because we need to iterate
        // the command buffer twice, we do this in one big copy_from_user to
        // avoid TOCTOU issues.
        let reader = UserSlice::new(
            UserPtr::from_addr(data.cmdbuf as _),
            data.cmdbuf_size as usize,
        )
        .reader();
        reader.read_all(&mut vec, GFP_KERNEL | __GFP_NOWARN)?;

        let objects = file.inner().objects();
        let ret = queue.lock().submit(
            bound_parent(device),
            id,
            syncs,
            data.in_sync_count as usize,
            &vec,
            objects,
        );

        match ret {
            Err(ERESTARTSYS) => Err(ERESTARTSYS),
            Err(e) => {
                dev_info!(
                    device.as_ref(),
                    "[File {} Queue {}]: IOCTL: submit failed! (submission ID: {} err: {:?})\n",
                    file.inner().id,
                    data.queue_id,
                    id,
                    e
                );
                Err(e)
            }
            Ok(()) => Ok(0),
        }
    }

    /// IOCTL: get_time: Get the current GPU timer value.
    pub(crate) fn get_time(
        _device: &RegisteredDevice,
        reg: &RegistrationData<'_>,
        data: &mut uapi::drm_asahi_get_time,
        file: &DrmFile,
    ) -> Result<u32> {
        if data.flags != 0 {
            cls_pr_debug!(Errors, "get_time: Unexpected flags\n");
            return Err(EINVAL);
        }

        if file.inner().g18.is_some() {
            let freq: u64;
            let raw: u64;
            // SAFETY: Assembly only reads the architected counter frequency and counter value.
            unsafe {
                core::arch::asm!(
                    "mrs {f}, CNTFRQ_EL0",
                    "mrs {x}, CNTPCT_EL0",
                    f = out(reg) freq,
                    x = out(reg) raw,
                );
            }
            if freq == 0 {
                return Err(EIO);
            }
            let ts_gcd = gcd(freq, NSEC_PER_SEC as u64);
            let num = (NSEC_PER_SEC as u64) / ts_gcd;
            let den = freq / ts_gcd;
            data.gpu_timestamp = (raw / den)
                .wrapping_mul(num)
                .wrapping_add(((raw % den).wrapping_mul(num)) / den);
            return Ok(0);
        }

        // TODO: Do this on device-init for perf.
        let gpu = reg.gpu()?;
        let frequency_hz = gpu.get_cfg().base_clock_hz as u64;
        let ts_gcd = gcd(frequency_hz, NSEC_PER_SEC as u64);

        let num = (NSEC_PER_SEC as u64) / ts_gcd;
        let den = frequency_hz / ts_gcd;

        let raw: u64;

        // SAFETY: Assembly only loads the timer
        unsafe {
            core::arch::asm!(
                "mrs {x}, CNTPCT_EL0",
                x = out(reg) raw
            );
        }

        data.gpu_timestamp = (raw * num) / den;

        Ok(0)
    }
}

impl Drop for File {
    fn drop(&mut self) {
        mod_pr_debug!("[File {}]: Closing...\n", self.id);
        if let Some(hub) = self.g18.take() {
            hub.close(self.id);
        }
    }
}
