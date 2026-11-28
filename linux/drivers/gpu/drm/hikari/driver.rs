// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! Top-level GPU driver implementation.

use kernel::{
    c_str,
    device::{
        self,
        Core, //
    },
    dma::{
        Device,
        DmaMask, //
    },
    drm,
    drm::ioctl,
    new_mutex,
    of,
    platform,
    prelude::*,
    sync::{
        aref::ARef,
        Arc,
        Mutex,
        SetOnce, //
    },
    time::Delta, //
};

use crate::{
    debug,
    file,
    g18,
    gem::AsahiObject,
    gpu,
    hw,
    regs, //
};

use kernel::macros::vtable;

/// DRM device data, fully initialized before the device is registered.
pub(crate) struct AsahiData {
    /// Sequence IDs of this device instance.
    pub(crate) ids: gpu::SequenceIDs,
    /// Whether this device provides queues for user submissions.
    pub(crate) user_submissions: bool,
    /// Where files meet the G18 service, if that takes user submissions.
    pub(crate) g18: Option<Arc<g18::UserHub>>,
}

/// State that lives exactly as long as the DRM registration, within the parent device binding.
///
/// Ioctls receive it directly. Work that can run outside an ioctl reaches it through [`LiveLink`].
#[pin_data(PinnedDrop)]
pub(crate) struct AsahiLive<'bound> {
    #[pin]
    fw: Mutex<KBox<dyn gpu::FirmwareMailbox + 'bound>>,
    pub(crate) lifecycle: Arc<dyn gpu::Lifecycle>,
    gpu: Option<Arc<dyn gpu::GpuManager>>,
    pub(crate) link: Arc<LiveLink>,
}

impl AsahiLive<'_> {
    /// Returns the manager for user submissions.
    pub(crate) fn gpu(&self) -> Result<&Arc<dyn gpu::GpuManager>> {
        self.gpu.as_ref().ok_or(ENODEV)
    }

    /// Sends a message to a firmware endpoint.
    pub(crate) fn send(&self, ep: u8, msg: u64) -> Result {
        self.fw.lock().send(ep, msg)
    }
}

#[pinned_drop]
impl PinnedDrop for AsahiLive<'_> {
    fn drop(self: Pin<&mut Self>) {
        // The device is unplugged or was never registered, so nothing can send to the firmware
        // anymore, but the firmware is not stopped. Fail pending work so that its fences signal,
        // and keep it allocated.
        self.lifecycle.detach();
    }
}

/// The registered DRM device, for work that can run outside an ioctl.
///
/// RTKit callbacks, scheduler jobs and kernel mapping teardown may start before the device is
/// registered and outlive its registration. They reach [`AsahiLive`] through this link, which
/// fails until the device is published and after it is unregistered.
pub(crate) struct LiveLink(SetOnce<ARef<AsahiDevice<drm::Ioctl>>>);

impl LiveLink {
    /// Creates a link that is not published yet.
    pub(crate) fn new() -> Self {
        Self(SetOnce::new())
    }

    /// Publishes the registered device. Later calls have no effect.
    pub(crate) fn publish(&self, dev: impl Into<ARef<AsahiDevice<drm::Ioctl>>>) {
        if self.0.as_ref().is_none() {
            self.0.populate(dev.into());
        }
    }

    /// Runs `f` with the registration data while the device is registered.
    ///
    /// `f` must be bounded, since it delays unregistration of every DRM device.
    pub(crate) fn with<R>(
        &self,
        f: impl for<'a> FnOnce(&'a AsahiLive<'a>) -> Result<R>,
    ) -> Result<R> {
        self.with_bound(|_, live| f(live))
    }

    /// Runs bounded work with the parent and registration data protected by one guard.
    pub(crate) fn with_bound<R>(
        &self,
        f: impl for<'a> FnOnce(&device::Device<device::Bound>, &'a AsahiLive<'a>) -> Result<R>,
    ) -> Result<R> {
        let dev = self.0.as_ref().ok_or(ENODEV)?;
        let guard = dev.registration_guard().ok_or(ENODEV)?;
        let parent: &platform::Device<device::Bound> = guard.as_ref();
        guard.registration_data_with(|live| f(parent.as_ref(), live))
    }
}

/// What drives a matched device.
pub(crate) enum Backend {
    /// Firmware that the driver boots with initialization data of its own.
    Agx(&'static hw::HwConfig),
    /// G18 on a firmware image that the bootloader installed.
    G18Cold,
}

/// Platform driver data, alive while the GPU platform device is bound.
pub(crate) enum AsahiPlatformData<'bound> {
    Agx {
        reg: drm::Registration<'bound, AsahiDriver>,
    },
    /// Registration ends before the runtime powers off and releases its mappings.
    G18 {
        _test: Option<g18::Control>,
        reg: Option<drm::Registration<'bound, AsahiDriver>>,
        _runtime: KBox<g18::Runtime<'bound>>,
    },
}

/// DRM driver type.
pub(crate) struct AsahiDriver;

/// Platform driver type.
pub(crate) struct AsahiPlatformDriver;

/// Convenience type alias for the DRM device type for this driver.
pub(crate) type AsahiDevice<C = drm::Normal> = drm::Device<AsahiDriver, C>;
pub(crate) type AsahiDevRef = ARef<AsahiDevice>;

pub(crate) fn parent_device(dev: &AsahiDevice) -> &device::Device {
    let parent: &platform::Device = dev.as_ref();
    parent.as_ref()
}

/// DRM Driver metadata
const INFO: drm::driver::DriverInfo = drm::driver::DriverInfo {
    major: 0,
    minor: 0,
    patchlevel: 0,
    name: c_str!("hikari"),
    desc: c_str!("Hikari Linux HGX Graphics"),
};

/// DRM Driver implementation for `AsahiDriver`.
#[vtable]
impl drm::driver::Driver for AsahiDriver {
    /// Our `DeviceData` type, reference-counted
    type Data = AsahiData;
    /// Data of one registration.
    type RegistrationData<'a> = AsahiLive<'a>;
    /// Our `File` type.
    type File = file::File;
    /// Our `Object` type.
    type Object = drm::gem::shmem::Object<AsahiObject>;
    /// The platform device the DRM device belongs to.
    type ParentDevice<Ctx: device::DeviceContext> = platform::Device<Ctx>;

    const INFO: drm::driver::DriverInfo = INFO;
    const FEAT_RENDER: bool = true;
    const FEAT_SYNCOBJ: bool = true;
    const FEAT_SYNCOBJ_TIMELINE: bool = true;

    kernel::declare_drm_ioctls! {
        (ASAHI_GET_PARAMS,      drm_asahi_get_params,
                          ioctl::RENDER_ALLOW, crate::file::File::get_params),
        (ASAHI_GET_TIME,        drm_asahi_get_time,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::get_time),
        (ASAHI_VM_CREATE,       drm_asahi_vm_create,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::vm_create),
        (ASAHI_VM_DESTROY,      drm_asahi_vm_destroy,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::vm_destroy),
        (ASAHI_VM_BIND,         drm_asahi_vm_bind,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::vm_bind),
        (ASAHI_GEM_CREATE,      drm_asahi_gem_create,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::gem_create),
        (ASAHI_GEM_MMAP_OFFSET, drm_asahi_gem_mmap_offset,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::gem_mmap_offset),
        (ASAHI_GEM_BIND_OBJECT, drm_asahi_gem_bind_object,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::gem_bind_object),
        (ASAHI_QUEUE_CREATE,    drm_asahi_queue_create,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::queue_create),
        (ASAHI_QUEUE_DESTROY,   drm_asahi_queue_destroy,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::queue_destroy),
        (ASAHI_SUBMIT,          drm_asahi_submit,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::submit),
    }
}

// OF Device ID table.s
kernel::of_device_table!(
    OF_TABLE,
    <AsahiPlatformDriver as platform::Driver>::IdInfo,
    [
        (
            of::DeviceId::new(c_str!("apple,agx-t8103")),
            Backend::Agx(&hw::t8103::HWCONFIG)
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t8112")),
            Backend::Agx(&hw::t8112::HWCONFIG)
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t6000")),
            Backend::Agx(&hw::t600x::HWCONFIG_T6000)
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t6001")),
            Backend::Agx(&hw::t600x::HWCONFIG_T6001)
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t6002")),
            Backend::Agx(&hw::t600x::HWCONFIG_T6002)
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t6020")),
            Backend::Agx(&hw::t602x::HWCONFIG_T6020)
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t6021")),
            Backend::Agx(&hw::t602x::HWCONFIG_T6021)
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t6022")),
            Backend::Agx(&hw::t602x::HWCONFIG_T6022)
        ),
        (
            of::DeviceId::new(c_str!("hikari,agx-g18-cold")),
            Backend::G18Cold
        ),
    ]
);

/// Longest wait for submitted GPU work to complete at unbind.
const DRAIN_TIMEOUT: Delta = Delta::from_secs(5);

/// Platform Driver implementation for `AsahiPlatformDriver`.
impl platform::Driver for AsahiPlatformDriver {
    type IdInfo = Backend;
    type Data<'bound> = AsahiPlatformData<'bound>;
    const OF_ID_TABLE: Option<of::IdTable<Self::IdInfo>> = Some(&OF_TABLE);

    /// Device probe function.
    fn probe<'bound>(
        pdev: &'bound platform::Device<Core<'_>>,
        info: Option<&'bound Self::IdInfo>,
    ) -> impl PinInit<Self::Data<'bound>, Error> + 'bound {
        debug::update_debug_flags();

        dev_info!(pdev.as_ref(), "Probing...\n");

        if gpu::torn_down() {
            dev_err!(
                pdev.as_ref(),
                "GPU firmware was torn down since boot, refusing to restart it\n"
            );
            return Err(EBUSY);
        }

        let cfg = match info.ok_or(ENODEV)? {
            Backend::Agx(cfg) => *cfg,
            Backend::G18Cold => {
                // SAFETY: Nothing has mapped or allocated DMA memory for this device yet; the
                // runtime created below is the first to do so.
                unsafe { pdev.dma_set_mask_and_coherent(DmaMask::try_new(g18::OAS)?)? };
                let user = if crate::module_parameters::g18_userspace.value() != 0 {
                    Some(g18::UserHub::new()?)
                } else {
                    None
                };
                let user_mode = user.is_some();
                let unreg = drm::UnregisteredDevice::<AsahiDriver>::new(
                    pdev,
                    Ok::<_, Error>(AsahiData {
                        ids: Default::default(),
                        user_submissions: user_mode,
                        g18: user.clone(),
                    }),
                )?;
                let link = Arc::new(LiveLink::new(), GFP_KERNEL)?;
                let mut runtime = g18::Runtime::bind(pdev, &unreg, link.clone(), user)?;
                // The coprocessors may run from here on, so the device stays bound.
                runtime.start();
                let reg = if runtime.is_idle() {
                    let register = || -> Result<_> {
                        let fw = runtime.take_mailboxes()?;
                        let lifecycle = runtime.lifecycle();
                        let live_link = link.clone();
                        let bound: &'bound device::Device<device::Bound> = pdev.as_ref();
                        // SAFETY: The registration is dropped before the runtime and before
                        // the platform device is unbound, including on registration failure.
                        let reg = unsafe {
                            drm::Registration::new(
                                bound,
                                unreg,
                                try_pin_init!(AsahiLive {
                                    fw <- new_mutex!(fw, "fw"),
                                    lifecycle,
                                    gpu: None,
                                    link: live_link,
                                }),
                                0,
                            )?
                        };
                        link.publish(reg.ioctl_device());
                        runtime.start_maintenance()?;
                        dev_info!(bound, "g18: completion service registered\n");
                        if user_mode {
                            runtime.attach_user();
                            dev_info!(
                                bound,
                                "g18: compute submissions open to one privileged client\n"
                            );
                        }
                        Ok(reg)
                    };
                    match register() {
                        Ok(reg) => Some(reg),
                        Err(error) => {
                            dev_err!(pdev.as_ref(), "g18: registration failed: {:?}\n", error);
                            None
                        }
                    }
                } else {
                    None
                };
                // Always expose G18 DVFS telemetry/control; only expose compute_test outside user_mode.
                let test = if reg.is_some() {
                    match runtime.test_control(!user_mode) {
                        Ok(control) => Some(control),
                        Err(error) => {
                            dev_warn!(
                                pdev.as_ref(),
                                "g18: debugfs control unavailable: {:?}\n",
                                error
                            );
                            None
                        }
                    }
                } else {
                    None
                };
                return Ok(AsahiPlatformData::G18 {
                    _test: test,
                    reg,
                    _runtime: runtime,
                });
            }
        };

        unsafe { pdev.dma_set_mask_and_coherent(DmaMask::try_new(cfg.uat_oas)?)? };

        let bound: &'bound device::Device<device::Bound> = pdev.as_ref();
        let res = regs::Resources::new(pdev)?;

        // Initialize misc MMIO
        res.init_mmio()?;

        let fwnode = pdev.as_ref().fwnode().ok_or(EIO)?;
        let compat: KVec<u32> = fwnode
            .property_read_array_vec(c_str!("apple,firmware-compat"), 3)?
            .required_by(pdev.as_ref())?;

        let unreg = drm::UnregisteredDevice::<AsahiDriver>::new(
            pdev,
            Ok::<_, Error>(AsahiData {
                ids: Default::default(),
                user_submissions: true,
                g18: None,
            }),
        )?;
        let link = Arc::new(LiveLink::new(), GFP_KERNEL)?;

        let (gpu, fw) = match (cfg.gpu_gen, cfg.gpu_variant, compat.as_slice()) {
            (hw::GpuGen::G13, _, &[12, 3, 0]) => {
                gpu::GpuManagerG13V12_3::start(&unreg, bound, res, cfg, link.clone())?
            }
            (hw::GpuGen::G14, hw::GpuVariant::G, &[12, 4, 0]) => {
                gpu::GpuManagerG14V12_4::start(&unreg, bound, res, cfg, link.clone())?
            }
            (hw::GpuGen::G13, _, &[13, 5, 0]) => {
                gpu::GpuManagerG13V13_5::start(&unreg, bound, res, cfg, link.clone())?
            }
            (hw::GpuGen::G14, hw::GpuVariant::G, &[13, 5, 0]) => {
                gpu::GpuManagerG14V13_5::start(&unreg, bound, res, cfg, link.clone())?
            }
            (hw::GpuGen::G14, _, &[13, 5, 0]) => {
                gpu::GpuManagerG14XV13_5::start(&unreg, bound, res, cfg, link.clone())?
            }
            _ => {
                dev_info!(
                    pdev.as_ref(),
                    "Unsupported GPU/firmware combination ({:?}, {:?}, {:?})\n",
                    cfg.gpu_gen,
                    cfg.gpu_variant,
                    compat
                );
                return Err(ENODEV);
            }
        };

        let live_link = link.clone();

        // SAFETY: The registration is stored in the platform driver data, which is dropped before
        // `pdev` is unbound, and is never leaked.
        let reg = unsafe {
            drm::Registration::new(
                bound,
                unreg,
                try_pin_init!(AsahiLive {
                    fw <- new_mutex!(fw, "fw"),
                    lifecycle: gpu.clone(),
                    gpu: Some(gpu),
                    link: live_link,
                }),
                0,
            )?
        };
        link.publish(reg.ioctl_device());

        Ok(AsahiPlatformData::Agx { reg })
    }

    /// Refuse new GPU work and let submitted work complete, while the firmware still answers.
    fn unbind<'bound>(pdev: &'bound platform::Device<Core<'_>>, this: Pin<&Self::Data<'bound>>) {
        let reg = match this.get_ref() {
            AsahiPlatformData::Agx { reg } | AsahiPlatformData::G18 { reg: Some(reg), .. } => reg,
            AsahiPlatformData::G18 { reg: None, .. } => return,
        };
        let Some(guard) = reg.ioctl_device().registration_guard() else {
            return;
        };
        let lifecycle = guard.registration_data_with(|live| live.lifecycle.clone());
        drop(guard);

        lifecycle.close_admission();
        if !lifecycle.drain(DRAIN_TIMEOUT) {
            dev_warn!(pdev.as_ref(), "GPU work still pending at unbind\n");
        }
    }
}
