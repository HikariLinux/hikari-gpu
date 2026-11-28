// SPDX-License-Identifier: MIT

//! Runtime of the G18 GPU on a firmware image that the bootloader installed.
//!
//! The bound platform device owns everything through which the host and the firmware reach each
//! other: both RTKit instances, the image, the host's part of the firmware address window, and
//! the GPU context that the host built.
//! Everything the firmware needs from the host is mapped before the GPU cluster is powered on,
//! because power-on starts both coprocessors.
//!
//! Once the cluster was powered on, the device stays bound whatever happened, and unbinding frees
//! host memory that the firmware can reach only after the cluster is off again.

use core::{mem::ManuallyDrop, ops::Range};

use kernel::{
    device::{
        Bound,
        Core,
        Device, //
    },
    of::reserved_mem,
    platform,
    prelude::*,
    soc::apple::rtkit::RtKit,
    sync::Arc,
    time::{
        delay::fsleep,
        Delta,
        Instant,
        Monotonic, //
    },
};

use crate::{
    alloc,
    driver::{AsahiDevice, LiveLink},
    fw::g18::dm,
    gpu,
    kernel_space::KernelSpace,
    pgtable::{
        prot::PROT_GPU_RO_FW_SHARED_RW,
        UAT_PGSZ, //
    },
};

mod channel;
mod commands;
mod context;
mod dvfs;
mod events;
mod flight;
mod frame;
mod job;
mod ksm;
mod kspace;
mod kwindow;
mod layout;
mod memory;
mod notify;
mod parameters;
mod power;
mod program;
mod queue;
mod remap;
mod render_input;
mod render_job;
mod render_layout;
mod render_submit;
mod role;
mod sched;
mod service;
mod soak;
mod submit;
mod tlb;
mod trial;
mod user;
mod verdict;
mod window;

use channel::Channel;
use context::{
    Gptbat,
    GpuContext, //
};
use dvfs::Dvfs;
use events::Events;
use job::OwnedJob;
use ksm::Ksm;
use kspace::SchedulerSpace;
pub(crate) use kspace::{
    KernelWindowRef,
    WindowMapping, //
};
use kwindow::KernelWindow;
use memory::{
    FirmwareImage,
    ImageLayout, //
};
use power::Power;
use role::{
    region_range,
    Role,
    RoleId,
    EP_INIT,
    EP_PEER,
    MSG_PEER_READY, //
};
use service::Service;
pub(crate) use soak::Control;
pub(crate) use user::UserHub;
use window::{
    HostPage,
    HostWindow, //
};

/// Highest physical address bit that this driver puts in a firmware page table entry.
///
/// A bring-up bound, not the address width of the hardware: the staging that built the image of
/// the passing hardware runs refuses physical addresses from `1 << 42` on, so no entry beyond
/// that has been tested.
pub(crate) const OAS: u32 = 42;
/// Size of the range that one entry of the firmware window's level-2 table translates, and
/// of the range that the whole table translates.
const L2_SLOT: u64 = (UAT_PGSZ * UAT_PGSZ / 8) as u64;
const L2_WINDOW: u64 = L2_SLOT * (UAT_PGSZ / 8) as u64;
/// Size of the blocks by which a kernel allocator grows.
const KERNEL_BLOCK: usize = 4 * UAT_PGSZ;
/// The `gpu` allocator's part of the kernel window, in eighths: where it starts, after the
/// private, shared and read-only shared parts, and how long it is.
const SCHEDULER_FIRST: u64 = 5;
const SCHEDULER_EIGHTHS: u64 = 1;
const MSG_INIT_TYPE: u64 = 0x81;

const INIT_TIMEOUT: Delta = Delta::from_secs(5);

/// How far [`Runtime::start()`] got.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Stage {
    Bound,
    Power,
    Boot,
    Init,
    Peer,
    Barrier,
    Remap,
    Context,
    QueueConfig,
    Ksm,
    Job,
    NextJob,
    QueueTest,
    Ready,
}

/// Both mailboxes. Host traffic after initialization only ever goes to GFX.
struct Mailboxes<'bound> {
    gfx1: RtKit<'bound, Role>,
    gfx: RtKit<'bound, Role>,
}

impl gpu::FirmwareMailbox for Mailboxes<'_> {
    fn send(&mut self, ep: u8, msg: u64) -> Result {
        self.gfx.send_message(ep, msg)
    }
}

pub(crate) struct Runtime<'bound> {
    dev: &'bound Device<Bound>,
    /// Transferred to the DRM registration after successful startup.
    mailboxes: Option<Mailboxes<'bound>>,
    roles: [Arc<Role>; 2],
    init_messages: [u64; 2],
    power: Power<'bound>,
    ksm: Ksm<'bound>,
    /// `None` only during drop.
    window: Option<HostWindow>,
    /// Work queue in the host window that carries a barrier. `run()` replaces its page once.
    queue: HostPage,
    /// Leave out the invalidation when the queue page is replaced, as a control experiment.
    skip_fw_tlbi: bool,
    service: ManuallyDrop<Arc<Service>>,
    kernel_window: KernelWindowRef,
    stage: Stage,
    result: Result,
}

struct Startup<'a, 'bound> {
    runtime: &'a mut Runtime<'bound>,
    channel: &'a mut Channel,
}

impl<'bound> Runtime<'bound> {
    /// Maps a new page holding a barrier queue at the next address of `window`.
    ///
    /// Kept out of line: its buffer would otherwise sit in the frame of [`Self::bind()`] while
    /// the job is built.
    #[inline(never)]
    fn barrier_queue(window: &mut HostWindow) -> Result<HostPage> {
        let page = window.alloc_page()?;
        let mut bytes = [0; dm::QUEUE_BYTES];
        dm::encode_barrier_queue(&mut bytes, window.next_va());
        window.write(&page, 0, &bytes)?;
        window.map_next(page, PROT_GPU_RO_FW_SHARED_RW)
    }

    /// Creates the kernel allocators, each on a part of the kernel window. What the `gpu`
    /// allocator hands out, the GPU also sees at the top of `gpu_window`: its scheduler space.
    #[inline(never)]
    fn kernel_allocators(
        drm: &AsahiDevice,
        window: &KernelWindowRef,
        gpu_window: &Range<u64>,
    ) -> Result<(KBox<gpu::KernelAllocators>, SchedulerSpace)> {
        let range = window.range();
        let eighth = (range.end - range.start) / 8;
        let gpu_base = gpu_window
            .end
            .checked_sub(SCHEDULER_EIGHTHS * eighth)
            .filter(|base| *base >= gpu_window.start)
            .ok_or(EINVAL)?;
        let firmware = range.start + SCHEDULER_FIRST * eighth;
        let firmware = firmware..firmware + SCHEDULER_EIGHTHS * eighth;
        let scheduler = SchedulerSpace::new(firmware, gpu_base)?;
        let mut next = range.start;
        let mut part = |eighths: u64, name: &str, window: KernelWindowRef| {
            let range = next..next + eighths * eighth;
            next = range.end;
            alloc::DefaultAllocator::new(
                drm,
                KernelSpace::G18(window),
                range,
                0x80,
                PROT_GPU_RO_FW_SHARED_RW,
                KERNEL_BLOCK,
                true,
                fmt!("G18 {}", name),
                false,
            )
        };
        let allocators = KBox::new(
            gpu::KernelAllocators {
                private: part(2, "Private", window.clone())?,
                shared: part(2, "Shared", window.clone())?,
                shared_ro: part(1, "RO Shared", window.clone())?,
                gpu: part(SCHEDULER_EIGHTHS, "GPU Shared", window.mirrored(&scheduler))?,
                gpu_ro: part(2, "GPU RO Shared", window.clone())?,
            },
            GFP_KERNEL,
        )?;
        Ok((allocators, scheduler))
    }

    #[inline(never)]
    fn bind_compute_job(
        dev: &Device<Bound>,
        node: &kernel::device::property::FwNode,
        image: &FirmwareImage,
        window: &mut HostWindow,
        context: &mut GpuContext,
        setup: job::Setup<'_, '_>,
    ) -> Result<KBox<OwnedJob>> {
        let job = OwnedJob::bind(dev, node, image, window, context, setup)?;
        Ok(KBox::new(job, GFP_KERNEL)?)
    }

    /// Takes ownership of the installed image and prepares everything the firmware needs from the
    /// host. Starts nothing: on failure, all of it is released again.
    ///
    /// The runtime is returned on the heap: it is large, and it is built deep in probe.
    pub(crate) fn bind(
        pdev: &'bound platform::Device<Core<'_>>,
        drm: &AsahiDevice,
        link: Arc<LiveLink>,
        user: Option<Arc<UserHub>>,
    ) -> Result<KBox<Self>> {
        let dev: &'bound Device<Bound> = pdev.as_ref();
        let node = dev.fwnode().ok_or(EINVAL)?;

        let power = Power::new(pdev)?;
        let ksm = Ksm::new(pdev)?;
        if !power.is_off() {
            dev_err!(dev, "GPU cluster is not powered off\n");
            return Err(EBUSY);
        }

        let roles = [Role::new(dev, RoleId::Gfx)?, Role::new(dev, RoleId::Gfx1)?];
        let image_region = reserved_mem::Region::by_name(node, c"image")?;
        let l2_region = reserved_mem::Region::by_name(node, c"shared-l2")?;
        let gptbat_region = reserved_mem::Region::by_name(node, c"gptbat")?;
        let regions = [
            region_range(&image_region),
            region_range(&l2_region),
            region_range(&gptbat_region),
            region_range(&roles[0].crash_region()),
            region_range(&roles[1].crash_region()),
        ];
        for (i, a) in regions.iter().enumerate() {
            if regions[i + 1..]
                .iter()
                .any(|b| a.start < b.end && b.start < a.end)
            {
                dev_err!(dev, "Firmware memory regions overlap\n");
                return Err(EINVAL);
            }
        }
        if l2_region.size() != UAT_PGSZ as u64 || gptbat_region.size() != UAT_PGSZ as u64 {
            return Err(EINVAL);
        }

        let init: KVec<u64> = node
            .property_read_array_vec(c"hikari,init-messages", 2)?
            .required_by(dev)?;
        let status: KVec<u32> = node
            .property_read_array_vec(c"hikari,status-offsets", 2)?
            .required_by(dev)?;
        let host: KVec<u64> = node
            .property_read_array_vec(c"hikari,host-window", 2)?
            .required_by(dev)?;
        let render_enabled = node.property_read_bool(c"hikari,render-test")
            || node.property_read_bool(c"hikari,render-userspace");
        let render_dm = if render_enabled {
            let offsets: KVec<u32> = node
                .property_read_array_vec(c"hikari,render-dm-offsets", 4)?
                .required_by(dev)?;
            Some([(offsets[0], offsets[1]), (offsets[2], offsets[3])])
        } else {
            None
        };
        let layout = ImageLayout {
            status: [status[0], status[1]],
            render_dm,
            dm_state: node
                .property_read(c"hikari,dm-state-offset")
                .required_by(dev)?,
            dm_ring: node
                .property_read(c"hikari,dm-ring-offset")
                .required_by(dev)?,
            event_state: node
                .property_read(c"hikari,event-state-offset")
                .required_by(dev)?,
            event_ring: node
                .property_read(c"hikari,event-ring-offset")
                .required_by(dev)?,
        };
        let init_messages = [init[0], init[1]];
        if init_messages.iter().any(|msg| msg >> 48 != MSG_INIT_TYPE) {
            return Err(EINVAL);
        }

        // SAFETY: "image" is reserved memory that the bootloader filled with the firmware image
        // and that nothing else in Linux maps. It stays reserved, and the service owns this mapping.
        let image = unsafe {
            FirmwareImage::new(
                image_region.start(),
                image_region.size().try_into()?,
                layout,
            )
        }?;
        for role in [RoleId::Gfx, RoleId::Gfx1] {
            if !image.status(role)?.is_cold() {
                dev_err!(dev, "{:?}: status is not cold\n", role);
                return Err(EBUSY);
            }
        }
        if !image.dm_at(0)? {
            dev_err!(dev, "Data master ring is not empty\n");
            return Err(EBUSY);
        }
        if render_enabled
            && (!image.dm_at_for(crate::fw::g18::ksm::DataMaster::Vertex, 0)?
                || !image.dm_at_for(crate::fw::g18::ksm::DataMaster::Fragment, 0)?)
        {
            return Err(EBUSY);
        }
        if !image.event_ring().is_unused(&image)? {
            dev_err!(dev, "Event ring is not empty\n");
            return Err(EBUSY);
        }

        let range = host[0]..host[0].checked_add(host[1]).ok_or(EINVAL)?;
        // SAFETY:
        // - "shared-l2" is the reserved page that the bootloader gives both coprocessors as the
        //   level-2 table of this window. Nothing else in Linux maps it.
        // - The device tree assigns `range` to the host. The bootloader and the firmware keep to
        //   entries outside it and change those with single 64-bit writes.
        // - The cluster is off, as checked above. Only `start()` powers it on, after `seal()`.
        // - `drop()` hands the window to `retain()` unless the cluster is off again.
        let mut window = unsafe { HostWindow::new(l2_region.start(), range.clone(), OAS) }?;
        let queue = Self::barrier_queue(&mut window)?;

        let kernel: KVec<u64> = node
            .property_read_array_vec(c"hikari,kernel-window", 2)?
            .required_by(dev)?;
        let kernel = kernel[0]..kernel[0].checked_add(kernel[1]).ok_or(EINVAL)?;
        if (kernel.start < range.end && range.start < kernel.end)
            || kernel.start / L2_WINDOW != range.start / L2_WINDOW
        {
            dev_err!(
                dev,
                "Kernel window must be a part of its own of the host's window\n"
            );
            return Err(EINVAL);
        }
        // SAFETY: As for the host window: the same table, and a range of it that the device
        // tree gives to the host alone. `run()` calls `power_on()` before it powers the
        // cluster on; until `drop()` saw the cluster off again, the window keeps everything.
        let kernel_window =
            KernelWindowRef::new(unsafe { KernelWindow::new(l2_region.start(), kernel, OAS) }?)?;
        let gpu_window: KVec<u64> = node
            .property_read_array_vec(c"hikari,gpu-window", 2)?
            .required_by(dev)?;
        let gpu_window = gpu_window[0]..gpu_window[0].checked_add(gpu_window[1]).ok_or(EINVAL)?;
        let (mut allocators, mut scheduler) =
            Self::kernel_allocators(drm, &kernel_window, &gpu_window).inspect_err(|_| {
                dev_err!(dev, "GPU window has no room for the scheduler space\n");
            })?;
        let (scheduler_firmware, scheduler_gpu) =
            (scheduler.firmware_range(), scheduler.gpu_range());
        dev_info!(
            dev,
            "g18: scheduler space {:#x}..{:#x} mirrored at GPU {:#x}..{:#x}\n",
            scheduler_firmware.start,
            scheduler_firmware.end,
            scheduler_gpu.start,
            scheduler_gpu.end
        );
        let extra_telemetry =
            Dvfs::discover_telemetry_rings(&image, init_messages, layout.event_state);
        if !extra_telemetry.is_empty() {
            dev_info!(
                dev,
                "g18: auto-discovered {} firmware telemetry rings\n",
                extra_telemetry.len()
            );
        }
        let events = Events::new(node, &image, &extra_telemetry, &mut allocators.bind(dev))?;
        let completion = events.notifier().completion();
        dev_info!(
            dev,
            "g18: notifier {:#x}, list {:#x}, threshold {:#x}\n",
            completion.notifier,
            completion.list,
            events.notifier().threshold_address()
        );

        // SAFETY: "gptbat" is the reserved page that the bootloader gives the GPU as its table
        // of translation table bases. Nothing else in Linux maps it, and the firmware does not
        // write it.
        let gptbat = unsafe { Gptbat::new(gptbat_region.start()) }?;
        // Every context borrows the firmware window of context 0. Its table must be memory that
        // stays reserved, and must lead to the level-2 table that the host window is part of.
        let firmware_root = image.offset_of(gptbat.firmware_root()?, UAT_PGSZ)?;
        if image.read64(firmware_root + 2 * 8)? != l2_region.start() | 3 {
            dev_err!(dev, "Context 0 does not translate the firmware window\n");
            return Err(EINVAL);
        }
        let slot: u32 = node.property_read(c"hikari,gpu-context").required_by(dev)?;
        // SAFETY: Only this runtime writes the slot or submits work to it. `run()` publishes
        // it before submitting that work; `drop()` retains it unless the cluster is off.
        let mut context = unsafe { GpuContext::new(gptbat, slot, OAS) }?;
        let setup = job::Setup {
            drm,
            manager: events.manager(),
            alloc: &mut allocators.bind(dev),
            scheduler: &mut scheduler,
            slot,
            completion,
            gpu_window,
        };
        let (job, render) = if render_enabled {
            (
                None,
                Some(render_job::RenderJob::bind(
                    dev,
                    node,
                    &image,
                    &mut window,
                    &mut context,
                    gptbat_region.start(),
                    setup,
                )?),
            )
        } else {
            (
                Some(Self::bind_compute_job(
                    dev,
                    node,
                    &image,
                    &mut window,
                    &mut context,
                    setup,
                )?),
                None,
            )
        };

        let channel = Channel {
            context: Some(context),
            job,
            render,
            dm_write: 0,
            render_dm_write: [0; 2],
            announced: 0,
            allocators,
            scheduler,
            pending: 0,
            user: KVec::new(),
        };
        let dvfs = match Dvfs::discover(&image, init_messages) {
            Ok(dvfs) => {
                let requested = crate::module_parameters::g18_max_pstate.value();
                match dvfs.configure_initial(&image, requested) {
                    Ok(cap) => {
                        dev_info!(
                            dev,
                            "g18: DVFS enabled: P1..=P{} ({}..={} MHz), cap P{} ({} MHz), power budget {} mW\n",
                            dvfs.max_pstate(),
                            dvfs.freq_mhz(1),
                            dvfs.freq_mhz(dvfs.max_pstate()),
                            cap,
                            dvfs.freq_mhz(cap),
                            dvfs.max_power_mw(),
                        );
                        Some(dvfs)
                    }
                    Err(error) => {
                        dev_warn!(dev, "g18: DVFS initial setup failed: {:?}\n", error);
                        None
                    }
                }
            }
            Err(error) => {
                dev_warn!(dev, "g18: DVFS unavailable for this firmware image: {:?}\n", error);
                None
            }
        };

        let service = Service::new(channel, image, dvfs, events, link, user)?;
        for role in &roles {
            role.attach(service.clone())?;
        }

        let rtkit = |id: RoleId| {
            // SAFETY:
            // - The `RtKit` is a field of the returned `Runtime`, which is the platform driver
            //   data or is dropped by probe, so it is dropped before `dev` is unbound. `drop()`
            //   retains only the host window, never an `RtKit`.
            // - Only this driver uses the two GPU mailboxes.
            // - `Role` has no `shmem_alloc()`, so neither it nor C allocates a shared buffer.
            // - `Role::shmem_map()` only returns the `CrashLog` of the role. Its address is the
            //   role's "crash" region: reserved memory inside the firmware image that Linux never
            //   allocates from, mapped for the coprocessor by tables in that image. Dropping a
            //   `CrashLog` or the `RtKit` removes a CPU mapping at most, so the region stays
            //   backed for as long as the coprocessor can run.
            unsafe { RtKit::new(dev, Some(id.mailbox()), 0, roles[id as usize].clone()) }
        };
        let mailboxes = Mailboxes {
            gfx1: rtkit(RoleId::Gfx1)?,
            gfx: rtkit(RoleId::Gfx)?,
        };

        let skip_fw_tlbi = node.property_read_bool(c"hikari,skip-fw-tlbi");
        Ok(KBox::init(
            init!(Self {
                dev,
                mailboxes: Some(mailboxes),
                roles,
                init_messages,
                power,
                ksm,
                window: Some(window),
                queue,
                skip_fw_tlbi,
                service: ManuallyDrop::new(service),
                kernel_window,
                stage: Stage::Bound,
                result: Err(ENODEV),
            }),
            GFP_KERNEL,
        )?)
    }

    /// Starts the firmware and runs the probe checks before registration.
    pub(crate) fn start(&mut self) {
        let service: Arc<Service> = Arc::clone(&self.service);
        let mut channel = service.channel.lock();
        Startup {
            runtime: self,
            channel: &mut channel,
        }
        .start();
    }

    /// Whether the firmware runs and nothing that was submitted to it is unfinished.
    pub(crate) fn is_idle(&self) -> bool {
        self.stage == Stage::Ready && self.service.channel.lock().is_idle() && !self.is_faulted()
    }

    pub(crate) fn take_mailboxes(&mut self) -> Result<KBox<dyn gpu::FirmwareMailbox + 'bound>> {
        Ok(KBox::new(self.mailboxes.take().ok_or(ENODEV)?, GFP_KERNEL)?)
    }

    pub(crate) fn lifecycle(&self) -> Arc<dyn gpu::Lifecycle> {
        let service: Arc<Service> = Arc::clone(&self.service);
        service
    }

    pub(crate) fn start_maintenance(&self) -> Result {
        self.service.start_maintenance()
    }

    pub(crate) fn test_control(&self, enable_compute_test: bool) -> Result<Control> {
        Control::new(Arc::clone(&self.service), enable_compute_test)
    }

    /// Lets DRM clients reach the service. To be called once the device is registered; the
    /// service withdraws itself when the registration ends.
    pub(crate) fn attach_user(&self) {
        if let Some(hub) = &self.service.user {
            hub.attach(Arc::clone(&self.service));
        }
    }

    fn is_faulted(&self) -> bool {
        self.service.is_faulted() || self.roles.iter().any(|role| role.is_faulted())
    }
}

impl<'bound> Startup<'_, 'bound> {
    /// Powers the cluster on, initializes both coprocessors, has the firmware consume one
    /// barrier from the host window and runs the job in the host's context.
    ///
    /// Never fails: the coprocessors may run from here on, so the caller must keep the runtime
    /// bound. [`Runtime::is_idle()`] tells whether the firmware can be used.
    pub(crate) fn start(&mut self) {
        self.runtime.result = match self.runtime.mailboxes.take() {
            Some(mut mailboxes) => {
                let result = self.run(&mut mailboxes);
                self.runtime.mailboxes = Some(mailboxes);
                result
            }
            None => Err(ENODEV),
        };
        let doorbells = [
            self.runtime.roles[0].rx_doorbells(),
            self.runtime.roles[1].rx_doorbells(),
        ];
        let (drains, recoveries) = self.runtime.service.counters();
        dev_info!(
            self.runtime.dev,
            "g18: completion service: doorbell drains {}, recoveries {}\n",
            drains,
            recoveries
        );
        let drained = self.runtime.service.events.drained();
        if self.channel.render.is_some() {
            use crate::fw::g18::ksm::DataMaster;
            dev_info!(
                self.runtime.dev,
                "g18: render DM indices: vertex {:?}, fragment {:?}\n",
                self.runtime
                    .service
                    .image
                    .dm_indices_for(DataMaster::Vertex),
                self.runtime
                    .service
                    .image
                    .dm_indices_for(DataMaster::Fragment)
            );
        }
        let (dm, queue) = (
            self.runtime.service.image.dm_indices(),
            self.channel.debug_rings(),
        );
        match self.runtime.result.and_then(|()| self.output()) {
            Ok(output) => dev_info!(
                self.runtime.dev,
                "g18: job done in host context, output {:x?}, host queue {:#x}, rx doorbells {:?}, \
                 events drained {}; flags {} unowned {} telemetry {}; jobs started {} \
                 finished {}; dm {:?}; queue {:?}; commands live {}; pending {} announced {}\n",
                output,
                self.runtime.queue.va(),
                doorbells,
                drained.events,
                drained.flags,
                drained.unowned,
                drained.telemetry,
                self.channel.started(),
                self.runtime.service.events.notifier().finished(),
                dm,
                queue,
                self.channel.live(),
                self.channel.pending,
                self.channel.announced
            ),
            Err(e) => {
                self.runtime.result = Err(e);
                dev_err!(
                    self.runtime.dev,
                    "g18: start FAILED at {:?}: {:?}, events drained {}, rx doorbells {:?}, \
                     last {:#x?}; flags {} unowned {} telemetry {}; jobs started {} finished {}; \
                     dm {:?}; queue {:?}; commands live {}; pending {} announced {}\n",
                    self.runtime.stage,
                    e,
                    drained.events,
                    doorbells,
                    [
                        self.runtime.roles[0].last_doorbell(),
                        self.runtime.roles[1].last_doorbell()
                    ],
                    drained.flags,
                    drained.unowned,
                    drained.telemetry,
                    self.channel.started(),
                    self.runtime.service.events.notifier().finished(),
                    dm,
                    queue,
                    self.channel.live(),
                    self.channel.pending,
                    self.channel.announced
                );
            }
        }
    }

    fn wait(&self, timeout: Delta, done: impl Fn(&Self) -> Result<bool>) -> Result {
        let start = Instant::<Monotonic>::now();
        loop {
            let expired = start.elapsed() >= timeout;
            if self.runtime.is_faulted() {
                return Err(EIO);
            }
            if done(self)? {
                return Ok(());
            }
            if expired {
                return Err(ETIMEDOUT);
            }
            fsleep(Delta::from_micros(200));
        }
    }

    fn run(&mut self, mailboxes: &mut Mailboxes<'bound>) -> Result {
        self.runtime.stage = Stage::Power;
        self.runtime.window.as_mut().ok_or(ENODEV)?.seal();
        self.runtime.kernel_window.power_on();
        self.channel.scheduler.power_on();
        self.runtime.power.on()?;

        self.runtime.stage = Stage::Boot;
        for rtk in [&mut mailboxes.gfx1, &mut mailboxes.gfx] {
            rtk.boot()?;
            rtk.start_endpoint(EP_INIT)?;
        }

        self.runtime.stage = Stage::Init;
        if self.runtime.is_faulted() {
            return Err(EIO);
        }
        mailboxes
            .gfx1
            .send_message(EP_INIT, self.runtime.init_messages[RoleId::Gfx1 as usize])?;
        mailboxes
            .gfx
            .send_message(EP_INIT, self.runtime.init_messages[RoleId::Gfx as usize])?;
        self.wait(INIT_TIMEOUT, |rt| {
            Ok(rt.runtime.roles.iter().all(|role| role.is_ready()))
        })?;
        for role in [RoleId::Gfx, RoleId::Gfx1] {
            if !self.runtime.service.image.status(role)?.is_ready() {
                return Err(EPROTO);
            }
        }

        self.runtime.stage = Stage::Peer;
        mailboxes.gfx1.start_endpoint(EP_PEER)?;
        mailboxes.gfx.start_endpoint(EP_PEER)?;
        mailboxes.gfx.send_message(EP_PEER, MSG_PEER_READY)?;
        mailboxes.gfx1.send_message(EP_PEER, MSG_PEER_READY)?;

        self.runtime.stage = Stage::Barrier;
        self.submit(mailboxes, self.runtime.queue, 1, true)?;

        self.runtime.stage = Stage::Remap;
        self.remap_host_queue(mailboxes)?;

        self.runtime.stage = Stage::Context;
        self.channel.context.as_mut().ok_or(ENODEV)?.publish()?;
        dev_info!(
            self.runtime.dev,
            "g18: host context published with firmware running\n"
        );
        self.runtime.service.start(self.runtime.dev)?;
        if self.channel.render.is_some() {
            self.run_render(mailboxes)?;
        } else {
            self.run_job(mailboxes)?;

            self.runtime.stage = Stage::NextJob;
            for index in 0..self.further_jobs() {
                self.run_next_job(mailboxes, index)?;
            }

            self.runtime.stage = Stage::QueueTest;
            for index in 0..self.phases() {
                self.run_phase(mailboxes, index)?;
            }
        }
        // Whatever the firmware reported after the last job was retired
        self.runtime.drain_events()?;

        self.runtime.stage = Stage::Ready;
        Ok(())
    }
}

impl Drop for Runtime<'_> {
    fn drop(&mut self) {
        // Stop both mailboxes and wait for their callbacks before anything else goes away
        drop(self.mailboxes.take());
        if self.stage == Stage::Ready {
            let _ = self.drain_events();
        }
        let service: Arc<Service> = Arc::clone(&self.service);
        let hub = service.user.clone();
        let mut channel = service.channel.lock();
        let (Some(window), Some(context)) = (self.window.take(), channel.context.take()) else {
            return;
        };
        if self.stage == Stage::Bound {
            // SAFETY: The cluster never ran; these objects are dropped once, here.
            unsafe {
                ManuallyDrop::drop(&mut self.service);
            }
            return;
        }

        crate::gpu::mark_torn_down();
        // Power-off is only known to be safe for coprocessors that are idle
        let off = if self.stage == Stage::Ready && channel.is_idle() && !self.is_faulted() {
            self.power.off()
        } else {
            Err(EBUSY)
        };
        let released = off.is_ok();
        match off {
            Ok(()) => {
                dev_info!(
                    self.dev,
                    "g18: GPU cluster is off, host window and context released\n"
                );
                // SAFETY: The cluster is off, and this runtime, which alone powers it on, is
                // being dropped.
                unsafe { self.kernel_window.power_off() };
                // SAFETY: As above; the context is dropped below and never used again.
                unsafe { channel.scheduler.power_off() };
                // The context maps pages of the window, so its tables go first
                if let Some(render) = channel.render.as_mut() {
                    render.release_client_contexts(true);
                }
                drop(context);
                drop(window);
                // SAFETY: The cluster is off; these objects are dropped once, here.
                unsafe {
                    ManuallyDrop::drop(&mut self.service);
                }
            }
            Err(e) => {
                dev_warn!(
                    self.dev,
                    "g18: GPU firmware left running ({:?}), host window and context retained\n",
                    e
                );
                if let Some(render) = channel.render.as_mut() {
                    render.release_client_contexts(false);
                }
                window.retain();
                context.retain();
            }
        }
        // The hub's lock is taken before the channel's everywhere else
        drop(channel);
        if let Some(hub) = hub {
            hub.settle(released);
        }
    }
}
