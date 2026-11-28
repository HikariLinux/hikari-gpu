// SPDX-License-Identifier: MIT

//! Userspace compute and isolated multi-client 3D render sessions on G18.
//!
//! In render mode, each DRM file that calls `VM_CREATE` receives its own hardware GPU context
//! slot (isolated UAT page table & ASID in GPTBAT) and dedicated TA/Fragment KSM queue pair,
//! allowing multiple clients to bind overlapping GPU virtual addresses and render concurrently.
//!
//! In compute mode, a single privileged client (`CAP_SYS_ADMIN`) shares the host context.

use core::{
    mem::ManuallyDrop,
    ops::Range,
    sync::atomic::{AtomicBool, Ordering},
};

use kernel::{
    bindings,
    device::{Bound, Device},
    dma_fence,
    drm::gem::{shmem, BaseObject},
    io::PhysAddr,
    new_mutex,
    prelude::*,
    sync::{aref::ARef, Arc, Mutex},
    time::{delay::fsleep, msecs_to_jiffies, Delta, Instant, Monotonic},
    uapi,
};

use crate::{
    driver::{AsahiDevRef, AsahiLive},
    file::{DrmFile, SyncItem},
    fw::g18::{
        compute::ProgramState,
        ksm::DataMaster,
        render::MAX_DIMENSION,
    },
    gem,
    pgtable::{
        prot::{
            Prot, PROT_GPU_FW_SHARED_RW, PROT_GPU_RO_FW_SHARED_RW, PROT_GPU_SHARED_WO,
        },
        UAT_PGMSK, UAT_PGSZ,
    },
    util::{AnyBitPattern, Reader},
    workqueue::WorkError,
};

use super::{
    channel::Channel,
    context::{GpuContext, UserAddressSpace},
    flight::{Flight, Program},
    frame,
    layout::JobLayout,
    program,
    render_job::{
        CLIENT_FIRST_CONTEXT, CLIENT_SCRATCH_BYTES, CLIENT_SLOTS, COMPUTE_FIRST_CONTEXT,
        COMPUTE_SLOTS, COMPUTE_SLOT_KERNEL_BASE, KERNEL_HEAP_END, SLOT_KERNEL_BASE, USER_CODE_END,
    },
    render_layout::{user_gpu_address, CODE_BASE},
    render_submit::{ClientComputeFlight, RenderFlight},
    role::{EP_PEER, MSG_DM_DOORBELL},
    service::Service,
    OAS,
};

const GENERATION: u32 = 18;
const VARIANT: u32 = b'G' as u32;
const CHIP_ID: u32 = 0x8152;
const NUM_CLUSTERS: u32 = 1;
const CORES_PER_CLUSTER: u32 = 10;
const CORE_MASK: u64 = 0x3ff;
const MAX_FREQ_KHZ: u32 = 1_735_000;
const TIMESTAMP_FREQ_HZ: u64 = 1_000_000_000;

const VM_ID: u32 = 1;
const MAX_QUEUES: usize = 64;
const MAX_OBJECTS: usize = 256;

const APERTURE_BYTES: u64 = 1 << 30;
const APERTURE_FIRST: u64 = 0x20_0000_0000;
const APERTURE_STEP: u64 = 0x10_0000_0000;
const APERTURE_LIMIT: u64 = 0x70_0000_0000;
const MESA_LOW_START: u64 = 0x1_0000_0000;
const MESA_LOW_END: u64 = 0x2_0000_0000;
const RENDER_USER_BASE: u64 = 0x100_0000_0000;
const CODE_HEAP_END: u64 = CODE_BASE + (1u64 << 32);
const MESA_VM_START: u64 = 0x101_0000_0000;
const MESA_VM_END: u64 = 0x3f0_0000_0000;
const MESA_VM_KERNEL_MIN: u64 = 0x2000_0000;

const MAX_BOUND_BYTES: u64 = 14 << 30;
const MAX_BINDINGS: usize = 16384;
const MAX_FLIGHTS: usize = 32;
const MAX_COMMANDS: usize = 64;
const MAX_ATTACHMENTS: u32 = 16;
const MAX_STREAM_BYTES: u64 = 256 << 10;

const JOB_TIMEOUT: Delta = Delta::from_secs(5);
const COMPUTE_JOB_TIMEOUT: Delta = Delta::from_secs(60);
const SLOT_ACQUIRE_TIMEOUT: Delta = Delta::from_secs(60);
const CLOSE_TIMEOUT: Delta = Delta::from_secs(10);
const IN_SYNC_TIMEOUT: Delta = Delta::from_secs(10);

const HEADER_BYTES: usize = core::mem::size_of::<uapi::drm_asahi_cmd_header>();
const ATTACHMENT_BYTES: usize = core::mem::size_of::<uapi::drm_asahi_attachment>();
const G18_COMPUTE_BYTES: usize = core::mem::size_of::<uapi::drm_asahi_cmd_g18_compute>();
const G18_RENDER_BYTES: usize = core::mem::size_of::<uapi::drm_asahi_cmd_g18_render>();
const RENDER_COMMAND_BYTES: usize = core::mem::size_of::<uapi::drm_asahi_cmd_render>();
const LEGACY_COMMAND_BYTES: usize = core::mem::size_of::<uapi::drm_asahi_cmd_compute>();

const _: () = assert!(G18_COMPUTE_BYTES == 64);
const _: () = assert!(G18_RENDER_BYTES == 104);

// SAFETY: The commands hold integers only and have no padding.
unsafe impl AnyBitPattern for uapi::drm_asahi_cmd_g18_compute {}
unsafe impl AnyBitPattern for uapi::drm_asahi_cmd_g18_render {}

struct Pin {
    _vmap: shmem::VMapOwned<gem::AsahiObject>,
    _gem: ARef<gem::Object>,
    _dev: AsahiDevRef,
}

impl Pin {
    fn new(gem: &ARef<gem::Object>) -> Result<Self> {
        Ok(Self {
            _vmap: gem.owned_vmap()?,
            _gem: gem.clone(),
            _dev: gem.dev().into(),
        })
    }
}

pub(super) struct Binding {
    range: Range<u64>,
    backing_bytes: u64,
    segments: KVec<(PhysAddr, usize)>,
    mapped: AtomicBool,
    pin: ManuallyDrop<Pin>,
}

impl Binding {
    fn is_mapped(&self) -> bool {
        self.mapped.load(Ordering::Acquire)
    }

    fn contains(&self, address: u64) -> bool {
        self.is_mapped() && self.range.start <= address && address < self.range.end
    }
}

impl Drop for Binding {
    fn drop(&mut self) {
        if *self.mapped.get_mut() {
            pr_warn!(
                "g18: client pages at {:#x}..{:#x} retained\n",
                self.range.start,
                self.range.end
            );
        } else {
            // SAFETY: The pin is dropped once, here, and nothing maps its pages for the GPU.
            unsafe { ManuallyDrop::drop(&mut self.pin) };
        }
    }
}

enum FlightKind {
    Compute(Flight),
    ClientCompute(ClientComputeFlight),
    Render(RenderFlight),
}

impl FlightKind {
    fn retired(&self) -> Result<bool> {
        match self {
            Self::Compute(flight) => flight.retired(),
            Self::ClientCompute(flight) => flight.retired(),
            Self::Render(flight) => flight.retired(),
        }
    }

    fn pending_count(&self) -> u32 {
        match self {
            Self::Compute(_) | Self::ClientCompute(_) => 1,
            Self::Render(_) => 2,
        }
    }

    fn ring_ticket(&self) -> Option<u64> {
        match self {
            Self::Compute(_) | Self::ClientCompute(_) => None,
            Self::Render(flight) => Some(flight.ring_ticket()),
        }
    }

    fn render_slot(&self) -> Option<usize> {
        match self {
            Self::Render(flight) => flight.client_index(),
            Self::Compute(_) | Self::ClientCompute(_) => None,
        }
    }

    fn compute_slot(&self) -> Option<usize> {
        match self {
            Self::ClientCompute(flight) => Some(flight.client_index()),
            Self::Compute(_) | Self::Render(_) => None,
        }
    }

    fn timeout(&self) -> Delta {
        match self {
            Self::Compute(_) | Self::ClientCompute(_) => COMPUTE_JOB_TIMEOUT,
            Self::Render(_) => JOB_TIMEOUT,
        }
    }
}

pub(super) struct UserFlight {
    kind: FlightKind,
    started: Instant<Monotonic>,
    _backing: KVec<Arc<Binding>>,
}

#[derive(Clone, Copy)]
struct WorkItem {
    work: Work,
    vdm_barrier: u16,
    cdm_barrier: u16,
}

#[derive(Clone, Copy)]
enum Work {
    Compute {
        stream: u64,
        bytes: u64,
        state: ProgramState,
    },
    Render {
        width: u32,
        height: u32,
        rasterization_disabled: bool,
        user: frame::User,
        /// When true, `ta_10110`/`ta_10118`/`ta_1c950`/`ta_1c880[1]` and any zero optional
        /// fragment pointers were supplied from the client's kernel-mapped scratch page.
        kernel_scratch: bool,
    },
}

impl Channel {
    fn target_context_mut(&mut self, client_slot: Option<usize>) -> Result<&mut GpuContext> {
        match client_slot {
            Some(ci) => self
                .render
                .as_mut()
                .ok_or(ENODEV)?
                .clients
                .get_mut(ci)
                .ok_or(EINVAL)?
                .active_context
                .as_mut()
                .ok_or(ENOENT),
            None => self.context.as_mut().ok_or(ENODEV),
        }
    }

    /// Reaps every completed client job across all active clients (out-of-order across clients).
    pub(super) fn reap_user(&mut self) -> Result {
        let mut kept = 0;
        let mut error = Ok(());
        let total = self.user.len();
        for index in 0..total {
            let status = self.user[index].kind.retired();
            match status {
                Ok(true) => {
                    let ring_ticket = self.user[index].kind.ring_ticket();
                    let pending_sub = self.user[index].kind.pending_count();
                    let render_slot = self.user[index].kind.render_slot();
                    let compute_slot = self.user[index].kind.compute_slot();
                    if let Some(ticket) = ring_ticket {
                        if let Some(render) = self.render.as_mut() {
                            render.retire_ring_lease(render_slot, ticket)?;
                            let queues = match render_slot {
                                Some(ci) => &mut render.clients[ci].queues,
                                None => &mut render.queues,
                            };
                            for queue in queues.iter_mut() {
                                if let Some(config) = &queue.config {
                                    if config.retired()? {
                                        queue.config.take();
                                    }
                                }
                            }
                        }
                    } else if let Some(csi) = compute_slot {
                        if let Some(render) = self.render.as_mut() {
                            if let Some(cslot) = render.compute_slots.get_mut(csi) {
                                if let Some(config) = &cslot.queue.config {
                                    if config.retired()? {
                                        cslot.queue.config.take();
                                    }
                                }
                            }
                        }
                    }
                    self.pending = self.pending.checked_sub(pending_sub).ok_or(EPROTO)?;
                }
                Ok(false) => {
                    if self.user[index].started.elapsed() > self.user[index].kind.timeout()
                        && error.is_ok()
                    {
                        error = Err(ETIMEDOUT);
                    }
                    self.user.swap(kept, index);
                    kept += 1;
                }
                Err(e) => {
                    if error.is_ok() {
                        error = Err(e);
                    }
                    self.user.swap(kept, index);
                    kept += 1;
                }
            }
        }
        self.user.truncate(kept);
        error
    }
}

impl Service {
    fn is_isolated_render(&self) -> bool {
        let channel = self.channel.lock();
        channel
            .render
            .as_ref()
            .is_some_and(|render| !render.clients.is_empty())
    }

    fn user_fault(&self, error: Error) {
        self.fault(if error == ETIMEDOUT {
            WorkError::Timeout
        } else {
            WorkError::Unknown
        });
    }

    pub(super) fn dump_diag(&self) {
        let channel = self.channel.lock();
        if let Some(render) = channel.render.as_ref() {
            let (drains, recoveries) = self.counters();
            pr_err!(
                "g18: diag: pending {} announced {} flights {} drains {} rec {} vdm {:?} fdm {:?} cdm {:?}\n",
                channel.pending,
                channel.announced,
                channel.user.len(),
                drains,
                recoveries,
                self.image.dm_indices_for(DataMaster::Vertex),
                self.image.dm_indices_for(DataMaster::Fragment),
                self.image.dm_indices_for(DataMaster::Compute),
            );
            for (ci, c) in render.clients.iter().enumerate() {
                pr_err!(
                    "g18: render slot {} (ctx {} pb {} ts {} gen {} leases {}): ta {:?} frag {:?} fin {}\n",
                    ci,
                    c.context_slot,
                    c.parameter_id,
                    c.next_timestamp,
                    c.context_generation,
                    c.ring_leases.len(),
                    super::queue::indices(&c.queues[0].ring),
                    super::queue::indices(&c.queues[1].ring),
                    c.notifier.finished(),
                );
            }
            for (csi, cs) in render.compute_slots.iter().enumerate() {
                pr_err!(
                    "g18: compute slot {} (ctx {} id {} ts {}): cdm {:?} fin {}\n",
                    csi,
                    cs.context_slot,
                    cs.compute_id,
                    cs.timestamp,
                    super::queue::indices(&cs.queue.ring),
                    cs.notifier.finished(),
                );
            }
        }
    }

    pub(super) fn maintain_user(&self) {
        if self.user.is_none() {
            return;
        }
        let result = {
            let mut channel = self.channel.lock();
            if channel.user.is_empty() && channel.announced == 0 {
                return;
            }
            channel
                .reap_user()
                .and_then(|()| channel.settle(self).map(|_| ()))
        };
        if let Err(error) = result {
            pr_err!("g18: client job failed: {:?}\n", error);
            self.dump_diag();
            self.user_fault(error);
        }
    }

    fn user_aperture(&self) -> Result<(Range<u64>, Option<u64>)> {
        let channel = self.channel.lock();
        if channel.job.is_none() && channel.render.is_none() {
            return Err(ENODEV);
        }
        let render_end = channel.render.as_ref().map(|render| render.gpu_window_start);
        let context = channel.context.as_ref().ok_or(ENODEV)?;
        let mut start = APERTURE_FIRST;
        while start < APERTURE_LIMIT {
            let range = start..start + APERTURE_BYTES;
            if context.is_free(&range) {
                return Ok((range, render_end));
            }
            start += APERTURE_STEP;
        }
        Err(ENOSPC)
    }

    fn new_user_aspace(&self) -> Result<UserAddressSpace> {
        let channel = self.channel.lock();
        if !self.is_accepting() {
            return Err(ENODEV);
        }
        let render = channel.render.as_ref().ok_or(ENODEV)?;
        UserAddressSpace::new(
            OAS,
            &render.shared_l2_slots,
            SLOT_KERNEL_BASE,
            COMPUTE_SLOT_KERNEL_BASE,
        )
    }

    /// Binds `aspace` onto Render hardware slot `ci` in O(1): patches one L1 descriptor for
    /// `SLOT_KERNEL_BASE`, atomically updates `GPTBAT[context_slot].ttb0`, and issues
    /// one ASID-scoped TLBI. Caller must ensure Render slot `ci` is quiet.
    fn bind_render_slot_aspace(&self, ci: usize, aspace: &mut UserAddressSpace) -> Result {
        let mut channel = self.channel.lock();
        if !self.is_accepting() {
            return Err(ENODEV);
        }
        let render = channel.render.as_mut().ok_or(ENODEV)?;
        let client = render.clients.get_mut(ci).ok_or(EINVAL)?;
        aspace.attach_render_l2(client.slot_l2_desc)?;
        client
            .active_context
            .as_mut()
            .ok_or(ENODEV)?
            .switch_ttb0(aspace.ttb())?;
        client.context_generation += 1;
        Ok(())
    }

    /// Restores Render hardware slot `ci`'s GPTBAT `ttb0` back to its permanent default context.
    fn restore_render_slot_default_aspace(&self, ci: usize) -> Result {
        let mut channel = self.channel.lock();
        let render = channel.render.as_mut().ok_or(ENODEV)?;
        let client = render.clients.get_mut(ci).ok_or(EINVAL)?;
        if let Some(ctx) = client.active_context.as_mut() {
            ctx.restore_default_ttb0()?;
            client.context_generation += 1;
        }
        Ok(())
    }

    /// Binds `aspace` onto Compute hardware slot `csi` in O(1): patches one L1 descriptor for
    /// `COMPUTE_SLOT_KERNEL_BASE`, atomically updates `GPTBAT[context_slot].ttb0`, and issues
    /// one ASID-scoped TLBI. Caller must ensure Compute slot `csi` is quiet.
    fn bind_compute_slot_aspace(&self, csi: usize, aspace: &mut UserAddressSpace) -> Result {
        let mut channel = self.channel.lock();
        if !self.is_accepting() {
            return Err(ENODEV);
        }
        let render = channel.render.as_mut().ok_or(ENODEV)?;
        let cslot = render.compute_slots.get_mut(csi).ok_or(ENODEV)?;
        aspace.attach_compute_l2(cslot.slot_l2_desc)?;
        cslot
            .active_context
            .as_mut()
            .ok_or(ENODEV)?
            .switch_ttb0(aspace.ttb())?;
        Ok(())
    }

    /// Restores Compute hardware slot `csi`'s GPTBAT `ttb0` back to its permanent default context.
    fn restore_compute_slot_default_aspace(&self, csi: usize) -> Result {
        let mut channel = self.channel.lock();
        let render = channel.render.as_mut().ok_or(ENODEV)?;
        let cslot = render.compute_slots.get_mut(csi).ok_or(EINVAL)?;
        if let Some(ctx) = cslot.active_context.as_mut() {
            ctx.restore_default_ttb0()?;
        }
        Ok(())
    }

    fn compute_slot_count(&self) -> usize {
        let channel = self.channel.lock();
        channel
            .render
            .as_ref()
            .map_or(0, |render| render.compute_slots.len())
    }

    fn create_client_vm(&self, client_slot: Option<usize>) -> Result {
        let Some(ci) = client_slot else {
            return Ok(());
        };
        let mut channel = self.channel.lock();
        if !self.is_accepting() {
            return Err(ENODEV);
        }
        channel
            .render
            .as_mut()
            .ok_or(ENODEV)?
            .activate_client_context(ci)
    }

    fn destroy_client_vm(&self, _client_slot: Option<usize>, _retain: bool) {
        // Isolated client contexts are pre-published while the cluster is off and stay published
        // until runtime teardown so their L1/L2 page tables are never freed under a live GPU.
        // All user page mappings are withdrawn via `user_unmap()` with per-ASID TLB invalidation.
    }

    fn client_scratch_gpu(&self, client_slot: Option<usize>) -> Result<u64> {
        let ci = client_slot.ok_or(ENODEV)?;
        let channel = self.channel.lock();
        let render = channel.render.as_ref().ok_or(ENODEV)?;
        Ok(render.clients.get(ci).ok_or(EINVAL)?.scratch_gpu)
    }

    fn user_map(
        &self,
        client_slot: Option<usize>,
        binding: &Binding,
        segments: &[(PhysAddr, usize)],
        prot: Prot,
        single_page: bool,
    ) -> Result {
        let error = {
            let mut channel = self.channel.lock();
            if !self.is_accepting() {
                return Err(ENODEV);
            }
            let context = channel.target_context_mut(client_slot)?;
            if !context.is_free(&binding.range) {
                return Err(EBUSY);
            }
            binding.mapped.store(true, Ordering::Release);
            // SAFETY: The binding pins the pages until `unmap_live()` or cluster power-off.
            match unsafe { context.map_segments_prot(binding.range.start, segments, prot, single_page) } {
                Ok(()) => return Ok(()),
                Err(error) => {
                    if context.is_free(&binding.range) {
                        binding.mapped.store(false, Ordering::Release);
                        return Err(error);
                    }
                    error
                }
            }
        };
        pr_err!(
            "g18: client mapping at {:#x} left in part: {:?}\n",
            binding.range.start,
            error
        );
        self.fault(WorkError::Unknown);
        Err(EIO)
    }

    fn user_quiet_render(&self, render_slot: Option<usize>) -> Result {
        if self.is_faulted() {
            return Err(EIO);
        }
        let result = {
            let mut channel = self.channel.lock();
            channel.reap_user().and_then(|()| {
                let busy = match render_slot {
                    Some(ci) => {
                        let flight_busy = channel
                            .user
                            .iter()
                            .any(|j| j.kind.render_slot() == Some(ci));
                        let ring_busy = channel
                            .render
                            .as_ref()
                            .and_then(|r| r.clients.get(ci))
                            .is_some_and(|c| {
                                !c.queues
                                    .iter()
                                    .all(|q| super::queue::indices(&q.ring).is_settled())
                            });
                        flight_busy || ring_busy
                    }
                    None => !channel.user.is_empty() || channel.pending != 0,
                };
                if busy {
                    Err(EBUSY)
                } else {
                    Ok(())
                }
            })
        };
        match result {
            Err(error) if error != EBUSY => {
                self.user_fault(error);
                Err(EIO)
            }
            result => result,
        }
    }

    fn user_quiet_compute(&self, compute_slot: usize) -> Result {
        if self.is_faulted() {
            return Err(EIO);
        }
        let result = {
            let mut channel = self.channel.lock();
            channel.reap_user().and_then(|()| {
                let flight_busy = channel
                    .user
                    .iter()
                    .any(|j| j.kind.compute_slot() == Some(compute_slot));
                let ring_busy = channel
                    .render
                    .as_ref()
                    .and_then(|r| r.compute_slots.get(compute_slot))
                    .is_some_and(|cs| !super::queue::indices(&cs.queue.ring).is_settled());
                if flight_busy || ring_busy {
                    Err(EBUSY)
                } else {
                    Ok(())
                }
            })
        };
        match result {
            Err(error) if error != EBUSY => {
                self.user_fault(error);
                Err(EIO)
            }
            result => result,
        }
    }

    fn user_unmap(&self, client_slot: Option<usize>, bindings: &[Arc<Binding>]) -> Result {
        if self.is_faulted() {
            return Err(EIO);
        }
        let result = {
            let mut channel = self.channel.lock();
            channel.reap_user().and_then(|()| {
                let busy = match client_slot {
                    Some(ci) => channel
                        .user
                        .iter()
                        .any(|j| j.kind.render_slot() == Some(ci)),
                    None => !channel.user.is_empty() || channel.pending != 0,
                };
                if busy {
                    return Err(EBUSY);
                }
                let context = channel.target_context_mut(client_slot)?;
                for binding in bindings {
                    if binding.is_mapped() {
                        context.unmap_live(binding.range.clone())?;
                        binding.mapped.store(false, Ordering::Release);
                    }
                }
                Ok(())
            })
        };
        match result {
            Err(error) if error != EBUSY => {
                self.user_fault(error);
                Err(EIO)
            }
            result => result,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn user_submit(
        &self,
        dev: &Device<Bound>,
        live: &AsahiLive<'_>,
        _file: u64,
        _ttb0: u64,
        render_slot: Option<usize>,
        compute_slot: Option<usize>,
        work: Work,
        backing: KVec<Arc<Binding>>,
    ) -> Result<ARef<dma_fence::Fence>> {
        let result = {
            let mut channel = self.channel.lock();
            if !self.is_accepting() {
                return Err(ENODEV);
            }
            match channel.reap_user() {
                Ok(()) => {
                    if channel.user.len() >= MAX_FLIGHTS {
                        return Err(EBUSY);
                    }
                    channel.user.reserve(1, GFP_KERNEL)?;
                    match work {
                        Work::Compute {
                            stream,
                            bytes,
                            state,
                        } => {
                            if let Some(csi) = compute_slot {
                                // G18's single-cluster KSM/UMA pool deadlocks if FDM (Render) and
                                // CDM (Compute) are simultaneously in flight on shared POOL_SLOT.
                                // Drain any active Render flights before launching CDM while
                                // preserving all Render hardware slot residencies untouched.
                                let render_busy = channel
                                    .user
                                    .iter()
                                    .any(|j| j.kind.render_slot().is_some())
                                    || channel.render.as_ref().is_some_and(|r| {
                                        r.clients.iter().any(|c| {
                                            !c.queues
                                                .iter()
                                                .all(|q| super::queue::indices(&q.ring).is_settled())
                                        })
                                    });
                                if render_busy {
                                    return Err(EBUSY);
                                }
                                let (flight, publication, queue_va, compute_id) = match channel
                                    .publish_client_compute(dev, self, csi, stream, bytes, state)
                                {
                                    Ok(ok) => ok,
                                    Err(error) => return Err(error),
                                };
                                let fence = flight.fence();
                                let job = UserFlight {
                                    kind: FlightKind::ClientCompute(flight),
                                    started: Instant::<Monotonic>::now(),
                                    _backing: backing,
                                };
                                channel
                                    .user
                                    .push(job, GFP_KERNEL)
                                    .map_err(Error::from)
                                    .and_then(|()| {
                                        channel.publish_dm_for(
                                            self,
                                            queue_va,
                                            DataMaster::Compute,
                                            compute_id as u8,
                                            publication,
                                        )
                                    })
                                    .and_then(|()| {
                                        live.send(
                                            EP_PEER,
                                            (MSG_DM_DOORBELL & !3) | DataMaster::Compute as u64,
                                        )
                                    })
                                    .map(|()| fence)
                            } else {
                                let program = Program::User {
                                    stream,
                                    bytes,
                                    state,
                                };
                                let (flight, publication) =
                                    match channel.publish_job(dev, self, program) {
                                        Ok(ok) => ok,
                                        Err(error) => return Err(error),
                                    };
                                let fence = flight.fence();
                                let job = UserFlight {
                                    kind: FlightKind::Compute(flight),
                                    started: Instant::<Monotonic>::now(),
                                    _backing: backing,
                                };
                                let queue = channel.compute()?.layout.queue;
                                channel
                                    .user
                                    .push(job, GFP_KERNEL)
                                    .map_err(Error::from)
                                    .and_then(|()| channel.publish_dm(self, queue, publication))
                                    .and_then(|()| live.send(EP_PEER, MSG_DM_DOORBELL))
                                    .map(|()| fence)
                            }
                        }
                        Work::Render {
                            width,
                            height,
                            rasterization_disabled,
                            user,
                            ..
                        } => {
                            // Drain any active CDM (Compute) flight before launching VDM/FDM so
                            // FDM and CDM never overlap on the shared single-cluster UMA pool.
                            let compute_busy = channel
                                .user
                                .iter()
                                .any(|j| j.kind.compute_slot().is_some())
                                || channel.render.as_ref().is_some_and(|r| {
                                    r.compute_slots
                                        .iter()
                                        .any(|cs| !super::queue::indices(&cs.queue.ring).is_settled())
                                });
                            if compute_busy {
                                return Err(EBUSY);
                            }
                            let (flight, publications, queues, ids) = match channel
                                .publish_render_frame(
                                    dev,
                                    self,
                                    render_slot,
                                    width,
                                    height,
                                    rasterization_disabled,
                                    user,
                                ) {
                                Ok(ok) => ok,
                                Err(error) => return Err(error),
                            };
                            let fence = flight.fence();
                            let job = UserFlight {
                                kind: FlightKind::Render(flight),
                                started: Instant::<Monotonic>::now(),
                                _backing: backing,
                            };
                            channel
                                .user
                                .push(job, GFP_KERNEL)
                                .map_err(Error::from)
                                .and_then(|()| {
                                    channel.publish_dm_for(
                                        self,
                                        queues[0],
                                        DataMaster::Vertex,
                                        ids[0] as u8,
                                        publications[0],
                                    )
                                })
                                .and_then(|()| {
                                    live.send(
                                        EP_PEER,
                                        (MSG_DM_DOORBELL & !3) | DataMaster::Vertex as u64,
                                    )
                                })
                                .and_then(|()| {
                                    channel.publish_dm_for(
                                        self,
                                        queues[1],
                                        DataMaster::Fragment,
                                        ids[1] as u8,
                                        publications[1],
                                    )
                                })
                                .and_then(|()| {
                                    live.send(
                                        EP_PEER,
                                        (MSG_DM_DOORBELL & !3) | DataMaster::Fragment as u64,
                                    )
                                })
                                .map(|()| fence)
                        }
                    }
                }
                Err(error) => Err(error),
            }
        };
        result.map_err(|error| {
            pr_err!("g18: client submission failed: {:?}\n", error);
            self.user_fault(error);
            EIO
        })
    }
}

struct Session {
    file: u64,
    /// True in isolated multi-client mode (unlimited sessions, decoupled Render & Compute O(1)
    /// GPTBAT `ttb0` switching). False in legacy host-context compute mode.
    isolated: bool,
    /// Currently resident Render hardware slot (`0..CLIENT_SLOTS`), or `None` when unassigned.
    render_slot: Option<usize>,
    /// Currently resident Compute hardware slot (`0..COMPUTE_SLOTS`), or `None` when unassigned.
    compute_slot: Option<usize>,
    /// Independent per-session lower-half UAT page table (present while `isolated && vm`).
    aspace: Option<UserAddressSpace>,
    /// Most recently submitted render & compute fences on this session for cross-DM barriers.
    last_render_fence: Option<ARef<dma_fence::Fence>>,
    last_compute_fence: Option<ARef<dma_fence::Fence>>,
    /// Independent monotonic LRU ticks updated on Render vs Compute submissions.
    render_last_used: u64,
    compute_last_used: u64,
    vm: bool,
    kernel_range: Option<Range<u64>>,
    queues: KVec<(u32, u64)>,
    next_queue_id: u32,
    objects: KVec<(u32, ARef<gem::Object>)>,
    next_object_id: u32,
    bindings: KVec<Arc<Binding>>,
    bound: u64,
}

impl Session {
    /// Whether this session currently owns live GPU page-table mappings in any hardware context.
    fn is_resident(&self) -> bool {
        !self.isolated || self.render_slot.is_some() || self.compute_slot.is_some()
    }

    fn resident_asids(&self) -> ([u8; 2], usize) {
        let mut out = [0u8; 2];
        let mut n = 0usize;
        if let Some(r) = self.render_slot {
            out[n] = (CLIENT_FIRST_CONTEXT + r as u32) as u8;
            n += 1;
        }
        if let Some(c) = self.compute_slot {
            out[n] = (COMPUTE_FIRST_CONTEXT + c as u32) as u8;
            n += 1;
        }
        (out, n)
    }

    fn recompute_bound(&mut self) {
        self.bound = self.bindings.iter().map(|b| b.backing_bytes).sum();
    }

    fn keep_mapped(&mut self) {
        let (mut kept, mut bound) = (0, 0);
        for index in 0..self.bindings.len() {
            if self.bindings[index].is_mapped() {
                bound += self.bindings[index].backing_bytes;
                self.bindings.swap(kept, index);
                kept += 1;
            }
        }
        self.bindings.truncate(kept);
        self.bound = bound;
    }
}

struct State {
    service: Option<Arc<Service>>,
    aperture: Option<Range<u64>>,
    render_end: Option<u64>,
    sessions: KVec<Session>,
    /// Monotonic counter for LRU hardware slot eviction across unlimited sessions.
    lru_clock: u64,
    /// Bindings orphaned by a faulted session; kept until `UserHub::settle()`.
    orphaned: KVec<Arc<Binding>>,
    /// Render hardware slots permanently poisoned by a faulted session.
    poisoned_render_slots: [bool; CLIENT_SLOTS],
    /// Compute hardware slots permanently poisoned by a faulted session.
    poisoned_compute_slots: [bool; COMPUTE_SLOTS],
}

impl State {
    /// Ensures `sessions[idx]` is resident in one of the `CLIENT_SLOTS` Render hardware contexts
    /// in O(1), without ever evicting or blocking any Compute slot.
    fn ensure_render_slot(&mut self, idx: usize, service: &Service) -> Result<Option<usize>> {
        if !self.sessions[idx].isolated {
            return Ok(None);
        }
        if let Some(slot) = self.sessions[idx].render_slot {
            self.lru_clock += 1;
            self.sessions[idx].render_last_used = self.lru_clock;
            return Ok(Some(slot));
        }

        let mut chosen = None;
        for slot in 0..CLIENT_SLOTS {
            if !self.poisoned_render_slots[slot]
                && !self.sessions.iter().any(|s| s.render_slot == Some(slot))
            {
                chosen = Some(slot);
                break;
            }
        }

        let mut evicted: Option<usize> = None;
        if chosen.is_none() {
            let mut candidates: [(u64, usize, usize); CLIENT_SLOTS] = [(0, 0, 0); CLIENT_SLOTS];
            let mut ncand = 0usize;
            for (v_idx, s) in self.sessions.iter().enumerate() {
                if v_idx == idx {
                    continue;
                }
                if let Some(slot) = s.render_slot {
                    if !self.poisoned_render_slots[slot] && ncand < CLIENT_SLOTS {
                        candidates[ncand] = (s.render_last_used, v_idx, slot);
                        ncand += 1;
                    }
                }
            }
            if ncand == 0 {
                return Err(ENODEV);
            }
            for i in 1..ncand {
                let key = candidates[i];
                let mut j = i;
                while j > 0 && candidates[j - 1].0 > key.0 {
                    candidates[j] = candidates[j - 1];
                    j -= 1;
                }
                candidates[j] = key;
            }
            for &(_, victim_idx, slot) in &candidates[..ncand] {
                match service.user_quiet_render(Some(slot)) {
                    Ok(()) => {
                        evicted = Some(victim_idx);
                        chosen = Some(slot);
                        break;
                    }
                    Err(err) if err == EBUSY => continue,
                    Err(err) => return Err(err),
                }
            }
        }

        let slot = chosen.ok_or(EBUSY)?;
        let aspace = self.sessions[idx].aspace.as_mut().ok_or(ENOENT)?;
        // Switch GPTBAT[slot].ttb0 + TLBI BEFORE detaching victim's L2 slot so hardware never sees
        // a resident table with a cleared kernel slot L2.
        service.bind_render_slot_aspace(slot, aspace)?;
        if let Some(victim_idx) = evicted {
            self.sessions[victim_idx].render_slot = None;
            if let Some(victim_aspace) = self.sessions[victim_idx].aspace.as_mut() {
                victim_aspace.detach_render_l2();
            }
        }
        self.lru_clock += 1;
        self.sessions[idx].render_last_used = self.lru_clock;
        self.sessions[idx].render_slot = Some(slot);
        Ok(Some(slot))
    }

    /// Ensures `sessions[idx]` is resident in one of the decoupled `COMPUTE_SLOTS` Compute
    /// hardware contexts in O(1), without ever evicting or blocking any Render slot.
    fn ensure_compute_slot(&mut self, idx: usize, service: &Service) -> Result<Option<usize>> {
        if !self.sessions[idx].isolated {
            return Ok(None);
        }
        let nslots = service.compute_slot_count().min(COMPUTE_SLOTS);
        if nslots == 0 {
            return Err(ENODEV);
        }
        if let Some(slot) = self.sessions[idx].compute_slot {
            self.lru_clock += 1;
            self.sessions[idx].compute_last_used = self.lru_clock;
            return Ok(Some(slot));
        }

        let mut chosen = None;
        for slot in 0..nslots {
            if !self.poisoned_compute_slots[slot]
                && !self.sessions.iter().any(|s| s.compute_slot == Some(slot))
            {
                chosen = Some(slot);
                break;
            }
        }

        let mut evicted: Option<usize> = None;
        if chosen.is_none() {
            let mut candidates: [(u64, usize, usize); COMPUTE_SLOTS] = [(0, 0, 0); COMPUTE_SLOTS];
            let mut ncand = 0usize;
            for (v_idx, s) in self.sessions.iter().enumerate() {
                if v_idx == idx {
                    continue;
                }
                if let Some(slot) = s.compute_slot {
                    if slot < nslots && !self.poisoned_compute_slots[slot] && ncand < COMPUTE_SLOTS
                    {
                        candidates[ncand] = (s.compute_last_used, v_idx, slot);
                        ncand += 1;
                    }
                }
            }
            if ncand == 0 {
                return Err(ENODEV);
            }
            for i in 1..ncand {
                let key = candidates[i];
                let mut j = i;
                while j > 0 && candidates[j - 1].0 > key.0 {
                    candidates[j] = candidates[j - 1];
                    j -= 1;
                }
                candidates[j] = key;
            }
            for &(_, victim_idx, slot) in &candidates[..ncand] {
                match service.user_quiet_compute(slot) {
                    Ok(()) => {
                        evicted = Some(victim_idx);
                        chosen = Some(slot);
                        break;
                    }
                    Err(err) if err == EBUSY => continue,
                    Err(err) => return Err(err),
                }
            }
        }

        let slot = chosen.ok_or(EBUSY)?;
        let aspace = self.sessions[idx].aspace.as_mut().ok_or(ENOENT)?;
        // Switch GPTBAT[slot].ttb0 + TLBI BEFORE detaching victim's L2 slot so hardware never sees
        // a resident table with a cleared compute kernel L2.
        service.bind_compute_slot_aspace(slot, aspace)?;
        if let Some(victim_idx) = evicted {
            self.sessions[victim_idx].compute_slot = None;
            if let Some(victim_aspace) = self.sessions[victim_idx].aspace.as_mut() {
                victim_aspace.detach_compute_l2();
            }
        }
        self.lru_clock += 1;
        self.sessions[idx].compute_last_used = self.lru_clock;
        self.sessions[idx].compute_slot = Some(slot);
        Ok(Some(slot))
    }

    fn session_idx(&self, file: u64) -> Result<usize> {
        self.sessions
            .iter()
            .position(|s| s.file == file)
            .ok_or(EACCES)
    }

    fn service_for(&self, file: u64) -> Result<(Arc<Service>, usize)> {
        let idx = self.session_idx(file)?;
        let service = self.service.clone().ok_or(ENODEV)?;
        Ok((service, idx))
    }

    fn aperture(&mut self, service: &Service) -> Result<(Range<u64>, Option<u64>)> {
        if let Some(aperture) = &self.aperture {
            return Ok((aperture.clone(), self.render_end));
        }
        let (aperture, render_end) = service.user_aperture()?;
        self.aperture = Some(aperture.clone());
        self.render_end = render_end;
        Ok((aperture, render_end))
    }

    fn range_allowed(
        &self,
        range: &Range<u64>,
        aperture: &Range<u64>,
        render_end: Option<u64>,
        kernel_range: Option<&Range<u64>>,
    ) -> bool {
        if let Some(kr) = kernel_range {
            if range.start < kr.end && kr.start < range.end {
                return false;
            }
        }
        if range.start >= aperture.start && range.end <= aperture.end {
            return true;
        }
        if let Some(render_end) = render_end {
            if range.start >= MESA_LOW_START && range.end <= MESA_LOW_END {
                return true;
            }
            if range.start >= CODE_BASE && range.end <= USER_CODE_END {
                return true;
            }
            if range.start >= KERNEL_HEAP_END && range.end <= CODE_HEAP_END {
                return true;
            }
            if range.start >= APERTURE_FIRST && range.end <= APERTURE_LIMIT {
                return true;
            }
            if range.start >= RENDER_USER_BASE && range.end <= render_end {
                return true;
            }
            if range.start >= MESA_VM_START && range.end <= MESA_VM_END {
                return true;
            }
        }
        false
    }
}

#[pin_data]
pub(crate) struct UserHub {
    #[pin]
    state: Mutex<State>,
}

impl UserHub {
    pub(crate) const CMDBUF_MAX: usize = 16384;
    pub(crate) const SYNCS_MAX: u32 = 64;

    pub(crate) fn new() -> Result<Arc<Self>> {
        Arc::pin_init(
            pin_init!(Self {
                state <- new_mutex!(
                    State {
                        service: None,
                        aperture: None,
                        render_end: None,
                        sessions: KVec::new(),
                        lru_clock: 0,
                        orphaned: KVec::new(),
                        poisoned_render_slots: [false; CLIENT_SLOTS],
                        poisoned_compute_slots: [false; COMPUTE_SLOTS],
                    },
                    "g18::UserHub"
                ),
            }),
            GFP_KERNEL,
        )
    }

    pub(super) fn attach(&self, service: Arc<Service>) {
        let previous = self.state.lock().service.replace(service);
        drop(previous);
    }

    pub(super) fn detach(&self) {
        let service = self.state.lock().service.take();
        drop(service);
    }

    pub(super) fn settle(&self, off: bool) {
        let (service, mut sessions, orphaned) = {
            let mut state = self.state.lock();
            (
                state.service.take(),
                core::mem::replace(&mut state.sessions, KVec::new()),
                core::mem::replace(&mut state.orphaned, KVec::new()),
            )
        };
        if off {
            for session in sessions.iter() {
                for binding in session.bindings.iter() {
                    binding.mapped.store(false, Ordering::Release);
                }
            }
            for binding in orphaned.iter() {
                binding.mapped.store(false, Ordering::Release);
            }
        } else {
            // GPU cluster is still live; retain any resident address spaces until reboot.
            for session in sessions.iter_mut() {
                if session.render_slot.is_some() || session.compute_slot.is_some() {
                    if let Some(aspace) = session.aspace.take() {
                        aspace.retain();
                    }
                }
            }
        }
        drop(sessions);
        drop(orphaned);
        drop(service);
    }

    pub(crate) fn open(&self, file: u64) -> Result {
        let mut state = self.state.lock();
        let service = match &state.service {
            Some(service) if !service.is_faulted() => service.clone(),
            _ => return Err(ENODEV),
        };
        let isolated = service.is_isolated_render();
        if !isolated {
            // Legacy host-context compute mode: require CAP_SYS_ADMIN and one client at a time.
            // SAFETY: `capable()` only reads the credentials of the current task.
            if !unsafe { bindings::capable(bindings::CAP_SYS_ADMIN as i32) } {
                return Err(EACCES);
            }
            if !state.sessions.is_empty() || !state.orphaned.is_empty() {
                return Err(EBUSY);
            }
            state.sessions.push(
                Session {
                    file,
                    isolated: false,
                    render_slot: None,
                    compute_slot: None,
                    aspace: None,
                    last_render_fence: None,
                    last_compute_fence: None,
                    render_last_used: 0,
                    compute_last_used: 0,
                    vm: false,
                    kernel_range: None,
                    queues: KVec::new(),
                    next_queue_id: 1,
                    objects: KVec::new(),
                    next_object_id: 1,
                    bindings: KVec::new(),
                    bound: 0,
                },
                GFP_KERNEL,
            )?;
            return Ok(());
        }

        // Isolated multi-client render+compute mode: unlimited sessions dynamically multiplexed
        // across decoupled Render (`CLIENT_SLOTS`) and Compute (`COMPUTE_SLOTS`) hardware pools
        // via O(1) GPTBAT `ttb0` switching.
        state.sessions.push(
            Session {
                file,
                isolated: true,
                render_slot: None,
                compute_slot: None,
                aspace: None,
                last_render_fence: None,
                last_compute_fence: None,
                render_last_used: 0,
                compute_last_used: 0,
                vm: false,
                kernel_range: None,
                queues: KVec::new(),
                next_queue_id: 1,
                objects: KVec::new(),
                next_object_id: 1,
                bindings: KVec::new(),
                bound: 0,
            },
            GFP_KERNEL,
        )?;
        Ok(())
    }

    pub(crate) fn close(&self, file: u64) {
        let mut state = self.state.lock();
        let Some(idx) = state.sessions.iter().position(|s| s.file == file) else {
            return;
        };
        let Ok(mut session) = state.sessions.remove(idx) else {
            return;
        };
        if session.isolated {
            if session.render_slot.is_some() || session.compute_slot.is_some() {
                let Some(service) = state.service.clone() else {
                    if let Some(aspace) = session.aspace.take() {
                        aspace.retain();
                    }
                    let _ = state.orphaned.reserve(session.bindings.len(), GFP_KERNEL);
                    for b in session.bindings.into_iter() {
                        let _ = state.orphaned.push(b, GFP_KERNEL);
                    }
                    return;
                };
                let mut leaked = false;
                if let Some(slot) = session.render_slot {
                    let start = Instant::<Monotonic>::now();
                    let quiet = loop {
                        match service.user_quiet_render(Some(slot)) {
                            Ok(()) => break true,
                            Err(error) if error == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                                fsleep(Delta::from_millis(5));
                            }
                            Err(_) => break false,
                        }
                    };
                    if quiet && service.restore_render_slot_default_aspace(slot).is_ok() {
                        session.render_slot = None;
                    } else {
                        pr_err!("g18: client closed with GPU work left on render slot {}\n", slot);
                        service.fault(WorkError::Timeout);
                        state.poisoned_render_slots[slot] = true;
                        leaked = true;
                    }
                }
                if let Some(cslot) = session.compute_slot {
                    let start = Instant::<Monotonic>::now();
                    let quiet = loop {
                        match service.user_quiet_compute(cslot) {
                            Ok(()) => break true,
                            Err(error) if error == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                                fsleep(Delta::from_millis(5));
                            }
                            Err(_) => break false,
                        }
                    };
                    if quiet && service.restore_compute_slot_default_aspace(cslot).is_ok() {
                        session.compute_slot = None;
                    } else {
                        pr_err!("g18: client closed with GPU work left on compute slot {}\n", cslot);
                        service.fault(WorkError::Timeout);
                        state.poisoned_compute_slots[cslot] = true;
                        leaked = true;
                    }
                }
                if leaked {
                    if let Some(aspace) = session.aspace.take() {
                        aspace.retain();
                    }
                    let _ = state.orphaned.reserve(session.bindings.len(), GFP_KERNEL);
                    for b in session.bindings.into_iter() {
                        let _ = state.orphaned.push(b, GFP_KERNEL);
                    }
                    return;
                }
            }
            // Session is no longer referenced by any hardware GPTBAT slot: safely drop its
            // private UAT page table and unpin all GEM bindings.
            drop(session.aspace.take());
            for b in session.bindings.iter() {
                b.mapped.store(false, Ordering::Release);
            }
            return;
        }

        // Legacy host-context compute teardown.
        let Some(service) = state.service.clone() else {
            let _ = state.orphaned.reserve(session.bindings.len(), GFP_KERNEL);
            for b in session.bindings.into_iter() {
                let _ = state.orphaned.push(b, GFP_KERNEL);
            }
            return;
        };
        let start = Instant::<Monotonic>::now();
        let quiet = loop {
            match service.user_quiet_render(None) {
                Ok(()) => break true,
                Err(error) if error == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                    fsleep(Delta::from_millis(5));
                }
                Err(_) => break false,
            }
        };
        let unmapped = quiet && (!session.vm || service.user_unmap(None, &session.bindings).is_ok());
        if !unmapped {
            pr_err!("g18: client closed with GPU work or mappings left\n");
            service.fault(WorkError::Timeout);
        }
        session.keep_mapped();
        if !session.bindings.is_empty() {
            let _ = state.orphaned.reserve(session.bindings.len(), GFP_KERNEL);
            for b in session.bindings.into_iter() {
                let _ = state.orphaned.push(b, GFP_KERNEL);
            }
        }
    }

    pub(crate) fn params(&self, file: u64) -> Result<uapi::drm_asahi_params_global> {
        let mut state = self.state.lock();
        let (service, _) = state.service_for(file)?;
        if service.is_faulted() {
            return Err(ENODEV);
        }
        let (aperture, render_end) = state.aperture(&service)?;
        let render = render_end.is_some();
        let max_frequency_khz = service
            .dvfs
            .as_ref()
            .map_or(MAX_FREQ_KHZ, |dvfs| dvfs.max_frequency_khz());
        let mut core_masks = [0u64; uapi::DRM_ASAHI_MAX_CLUSTERS as usize];
        core_masks[0] = CORE_MASK;
        Ok(uapi::drm_asahi_params_global {
            features: if render {
                uapi::drm_asahi_feature_DRM_ASAHI_FEATURE_SOFT_FAULTS as u64
            } else {
                0
            },
            gpu_generation: GENERATION,
            gpu_variant: VARIANT,
            gpu_revision: 0,
            chip_id: CHIP_ID,
            num_dies: 1,
            num_clusters_total: NUM_CLUSTERS,
            num_cores_per_cluster: CORES_PER_CLUSTER,
            max_frequency_khz,
            core_masks,
            vm_start: if render { MESA_VM_START } else { aperture.start },
            vm_end: if render { MESA_VM_END } else { aperture.end },
            vm_kernel_min_size: if render { MESA_VM_KERNEL_MIN } else { 0 },
            max_commands_per_submission: MAX_COMMANDS as u32,
            max_attachments: MAX_ATTACHMENTS,
            command_timestamp_frequency_hz: TIMESTAMP_FREQ_HZ,
        })
    }

    pub(crate) fn check_vm(&self, file: u64, vm_id: u32) -> Result {
        let state = self.state.lock();
        let (_, idx) = state.service_for(file)?;
        if vm_id != VM_ID || !state.sessions[idx].vm {
            return Err(ENOENT);
        }
        Ok(())
    }

    pub(crate) fn vm_create(&self, file: u64, data: &mut uapi::drm_asahi_vm_create) -> Result {
        if data.pad != 0 {
            return Err(EINVAL);
        }
        let kernel_range = if data.kernel_start == 0 && data.kernel_end == 0 {
            None
        } else {
            if (data.kernel_start | data.kernel_end) & UAT_PGMSK as u64 != 0
                || data.kernel_start < MESA_VM_START
                || data.kernel_end > MESA_VM_END
                || data.kernel_end.checked_sub(data.kernel_start).ok_or(EINVAL)?
                    < MESA_VM_KERNEL_MIN
            {
                return Err(EINVAL);
            }
            Some(data.kernel_start..data.kernel_end)
        };
        let mut state = self.state.lock();
        let (service, idx) = state.service_for(file)?;
        state.aperture(&service)?;
        if state.sessions[idx].vm {
            return Err(EBUSY);
        }
        if state.sessions[idx].isolated {
            state.sessions[idx].aspace = Some(service.new_user_aspace()?);
        } else if state.sessions[idx].is_resident() {
            let render_slot = state.sessions[idx].render_slot;
            service.create_client_vm(render_slot)?;
        }
        state.sessions[idx].vm = true;
        state.sessions[idx].kernel_range = kernel_range;
        data.vm_id = VM_ID;
        Ok(())
    }

    pub(crate) fn vm_destroy(&self, file: u64, data: &uapi::drm_asahi_vm_destroy) -> Result {
        if data.pad != 0 {
            return Err(EINVAL);
        }
        let mut state = self.state.lock();
        let (service, idx) = state.service_for(file)?;
        if data.vm_id != VM_ID || !state.sessions[idx].vm {
            return Err(ENOENT);
        }
        if !state.sessions[idx].queues.is_empty() {
            return Err(EBUSY);
        }
        if state.sessions[idx].isolated {
            if let Some(slot) = state.sessions[idx].render_slot {
                let start = Instant::<Monotonic>::now();
                loop {
                    match service.user_quiet_render(Some(slot)) {
                        Ok(()) => break,
                        Err(err) if err == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                            fsleep(Delta::from_micros(200));
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
            if let Some(cslot) = state.sessions[idx].compute_slot {
                let start = Instant::<Monotonic>::now();
                loop {
                    match service.user_quiet_compute(cslot) {
                        Ok(()) => break,
                        Err(err) if err == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                            fsleep(Delta::from_micros(200));
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
            if let Some(slot) = state.sessions[idx].render_slot {
                service.restore_render_slot_default_aspace(slot)?;
                state.sessions[idx].render_slot = None;
            }
            if let Some(cslot) = state.sessions[idx].compute_slot {
                service.restore_compute_slot_default_aspace(cslot)?;
                state.sessions[idx].compute_slot = None;
            }
            drop(state.sessions[idx].aspace.take());
            for b in state.sessions[idx].bindings.iter() {
                b.mapped.store(false, Ordering::Release);
            }
        } else if state.sessions[idx].is_resident() {
            let render_slot = state.sessions[idx].render_slot;
            let result = service.user_unmap(render_slot, &state.sessions[idx].bindings);
            if result.is_err() {
                state.sessions[idx].keep_mapped();
                return result;
            }
            service.destroy_client_vm(render_slot, false);
            state.sessions[idx].render_slot = None;
        }
        state.sessions[idx].bindings.clear();
        state.sessions[idx].bound = 0;
        state.sessions[idx].vm = false;
        Ok(())
    }

    pub(crate) fn vm_bind(
        &self,
        dev: &Device<Bound>,
        file: &DrmFile,
        id: u64,
        vm_id: u32,
        op: &uapi::drm_asahi_gem_bind_op,
    ) -> Result {
        if (op.addr | op.range | op.offset) & UAT_PGMSK as u64 != 0 || op.range == 0 {
            return Err(EINVAL);
        }
        let range = op.addr..op.addr.checked_add(op.range).ok_or(EINVAL)?;
        if op.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_UNBIND != 0 {
            if op.flags != uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_UNBIND
                || op.handle != 0
                || op.offset != 0
            {
                return Err(EINVAL);
            }
            return self.unbind(id, vm_id, range);
        }

        let read = op.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_READ != 0;
        let write = op.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_WRITE != 0;
        let single_page = op.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_SINGLE_PAGE != 0;
        let allowed = uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_READ
            | uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_WRITE
            | uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_SINGLE_PAGE;
        if op.flags & !allowed != 0 || (!read && !write) {
            return Err(EINVAL);
        }
        let prot = match (read, write) {
            (true, true) => PROT_GPU_FW_SHARED_RW,
            (true, false) => PROT_GPU_RO_FW_SHARED_RW,
            (false, true) => PROT_GPU_SHARED_WO,
            (false, false) => return Err(EINVAL),
        };
        let bo = gem::Object::lookup_handle(file, op.handle)?;
        let backing_bytes = if single_page { UAT_PGSZ as u64 } else { op.range };
        let end = op.offset.checked_add(backing_bytes).ok_or(EINVAL)?;
        if end > bo.size() as u64 {
            return Err(EINVAL);
        }

        let mut state = self.state.lock();
        let (service, idx) = state.service_for(id)?;
        if vm_id != VM_ID || !state.sessions[idx].vm {
            return Err(ENOENT);
        }
        let (aperture, render_end) = state.aperture(&service)?;
        let kernel_range = state.sessions[idx].kernel_range.clone();
        if !state.range_allowed(&range, &aperture, render_end, kernel_range.as_ref()) {
            return Err(EINVAL);
        }
        let session = &mut state.sessions[idx];
        if session
            .bindings
            .iter()
            .any(|b| range.start < b.range.end && b.range.start < range.end)
        {
            return Err(EBUSY);
        }
        if session.bindings.len() >= MAX_BINDINGS
            || session.bound + backing_bytes > MAX_BOUND_BYTES
        {
            return Err(ENOSPC);
        }
        session.bindings.reserve(1, GFP_KERNEL)?;
        let resident = session.is_resident();
        let render_slot = session.render_slot;

        let pin = Pin::new(&bo)?;
        let segments = if single_page {
            let one = Self::segments(dev, &bo, op.offset as usize, UAT_PGSZ)?;
            let phys = one.first().ok_or(EINVAL)?.0;
            let mut single = KVec::with_capacity(1, GFP_KERNEL)?;
            single.push((phys, op.range as usize), GFP_KERNEL)?;
            single
        } else {
            Self::segments(dev, &bo, op.offset as usize, op.range as usize)?
        };
        let binding = Arc::new(
            Binding {
                range,
                backing_bytes,
                segments,
                mapped: AtomicBool::new(false),
                pin: ManuallyDrop::new(pin),
            },
            GFP_KERNEL,
        )?;
        let mapped = if state.sessions[idx].isolated {
            let is_res = state.sessions[idx].render_slot.is_some()
                || state.sessions[idx].compute_slot.is_some();
            let aspace = state.sessions[idx].aspace.as_mut().ok_or(ENOENT)?;
            if !aspace.is_free(&binding.range) {
                return Err(EBUSY);
            }
            binding.mapped.store(true, Ordering::Release);
            // SAFETY: The binding pins the pages until unmap or cluster power-off.
            match unsafe {
                aspace.map_segments_prot(
                    binding.range.start,
                    &binding.segments,
                    prot,
                    single_page,
                    is_res,
                )
            } {
                Ok(()) => Ok(()),
                Err(err) => {
                    if aspace.is_free(&binding.range) {
                        binding.mapped.store(false, Ordering::Release);
                    }
                    Err(err)
                }
            }
        } else if resident {
            service.user_map(render_slot, &binding, &binding.segments, prot, single_page)
        } else {
            Ok(())
        };
        if mapped.is_ok() || binding.is_mapped() {
            state.sessions[idx].bindings.push(binding, GFP_KERNEL)?;
            state.sessions[idx].bound += backing_bytes;
        }
        mapped
    }

    fn segments(
        dev: &Device<Bound>,
        bo: &ARef<gem::Object>,
        offset: usize,
        len: usize,
    ) -> Result<KVec<(PhysAddr, usize)>> {
        let sgt = bo.sg_table(dev)?;
        let mut segments = KVec::new();
        let (mut skip, mut left) = (offset, len);
        for segment in sgt.iter() {
            if left == 0 {
                break;
            }
            let bytes = segment.dma_len() as usize;
            if skip >= bytes {
                skip -= bytes;
                continue;
            }
            let take = (bytes - skip).min(left);
            let address = (segment.dma_address() as PhysAddr)
                .checked_add(skip as PhysAddr)
                .ok_or(EINVAL)?;
            if (address as usize | take) & UAT_PGMSK != 0 {
                return Err(EINVAL);
            }
            segments.push((address, take), GFP_KERNEL)?;
            skip = 0;
            left -= take;
        }
        if left != 0 {
            return Err(EINVAL);
        }
        Ok(segments)
    }

    fn unbind(&self, file: u64, vm_id: u32, range: Range<u64>) -> Result {
        let mut state = self.state.lock();
        let (service, idx) = state.service_for(file)?;
        if vm_id != VM_ID || !state.sessions[idx].vm {
            return Err(ENOENT);
        }
        let pos = state.sessions[idx]
            .bindings
            .iter()
            .position(|b| b.range == range)
            .ok_or(EINVAL)?;
        if state.sessions[idx].isolated {
            if let Some(slot) = state.sessions[idx].render_slot {
                let start = Instant::<Monotonic>::now();
                loop {
                    match service.user_quiet_render(Some(slot)) {
                        Ok(()) => break,
                        Err(err) if err == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                            fsleep(Delta::from_micros(200));
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
            if let Some(cslot) = state.sessions[idx].compute_slot {
                let start = Instant::<Monotonic>::now();
                loop {
                    match service.user_quiet_compute(cslot) {
                        Ok(()) => break,
                        Err(err) if err == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                            fsleep(Delta::from_micros(200));
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
            let (asids, nasids) = state.sessions[idx].resident_asids();
            let b_range = state.sessions[idx].bindings[pos].range.clone();
            if state.sessions[idx].bindings[pos].is_mapped() {
                let aspace = state.sessions[idx].aspace.as_mut().ok_or(ENOENT)?;
                aspace.unmap_range(b_range, &asids[..nasids])?;
                state.sessions[idx].bindings[pos]
                    .mapped
                    .store(false, Ordering::Release);
            }
        } else if state.sessions[idx].is_resident() {
            let render_slot = state.sessions[idx].render_slot;
            let result = service.user_unmap(
                render_slot,
                core::slice::from_ref(&state.sessions[idx].bindings[pos]),
            );
            if result.is_err() {
                if !state.sessions[idx].bindings[pos].is_mapped() {
                    let _ = state.sessions[idx].bindings.remove(pos);
                    state.sessions[idx].recompute_bound();
                }
                return result;
            }
        }
        let _ = state.sessions[idx].bindings.remove(pos);
        state.sessions[idx].recompute_bound();
        Ok(())
    }

    pub(crate) fn unbind_gem_object(&self, file: u64, bo: &gem::Object) -> Result {
        let mut state = self.state.lock();
        let Some(idx) = state.sessions.iter().position(|s| s.file == file) else {
            return Ok(());
        };
        let Some(service) = state.service.clone() else {
            return Ok(());
        };
        if service.is_faulted() {
            return Ok(());
        }
        let mut matching = KVec::new();
        for binding in state.sessions[idx].bindings.iter() {
            if core::ptr::eq(&*binding.pin._gem, bo) {
                matching.push(binding.clone(), GFP_KERNEL)?;
            }
        }
        if matching.is_empty() {
            return Ok(());
        }
        let result = if state.sessions[idx].isolated {
            if let Some(slot) = state.sessions[idx].render_slot {
                let start = Instant::<Monotonic>::now();
                loop {
                    match service.user_quiet_render(Some(slot)) {
                        Ok(()) => break,
                        Err(error) if error == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                            fsleep(Delta::from_millis(5));
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
            if let Some(cslot) = state.sessions[idx].compute_slot {
                let start = Instant::<Monotonic>::now();
                loop {
                    match service.user_quiet_compute(cslot) {
                        Ok(()) => break,
                        Err(error) if error == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                            fsleep(Delta::from_millis(5));
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
            let (asids, nasids) = state.sessions[idx].resident_asids();
            let aspace = state.sessions[idx].aspace.as_mut().ok_or(ENOENT)?;
            let mut err = Ok(());
            for binding in matching.iter() {
                if binding.is_mapped() {
                    match aspace.unmap_range(binding.range.clone(), &asids[..nasids]) {
                        Ok(()) => binding.mapped.store(false, Ordering::Release),
                        Err(e) => {
                            err = Err(e);
                            break;
                        }
                    }
                }
            }
            err
        } else if state.sessions[idx].is_resident() {
            let render_slot = state.sessions[idx].render_slot;
            let start = Instant::<Monotonic>::now();
            loop {
                match service.user_unmap(render_slot, &matching) {
                    Ok(()) => break Ok(()),
                    Err(error) if error == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                        fsleep(Delta::from_millis(5));
                    }
                    Err(error) => break Err(error),
                }
            }
        } else {
            Ok(())
        };
        let mut kept = 0usize;
        for index in 0..state.sessions[idx].bindings.len() {
            let b = &state.sessions[idx].bindings[index];
            let remove = core::ptr::eq(&*b.pin._gem, bo) && !b.is_mapped();
            if !remove {
                state.sessions[idx].bindings.swap(kept, index);
                kept += 1;
            }
        }
        state.sessions[idx].bindings.truncate(kept);
        state.sessions[idx].recompute_bound();
        result
    }

    pub(crate) fn bind_object(
        &self,
        file: &DrmFile,
        id: u64,
        data: &mut uapi::drm_asahi_gem_bind_object,
    ) -> Result {
        if data.vm_id != 0 {
            return Err(EINVAL);
        }
        match data.op {
            uapi::drm_asahi_bind_object_op_DRM_ASAHI_BIND_OBJECT_OP_BIND => {
                if (data.range | data.offset) & UAT_PGMSK as u64 != 0
                    || data.flags
                        != uapi::drm_asahi_bind_object_flags_DRM_ASAHI_BIND_OBJECT_USAGE_TIMESTAMPS
                {
                    return Err(EINVAL);
                }
                let bo = gem::Object::lookup_handle(file, data.handle)?;
                let end = data.offset.checked_add(data.range).ok_or(EINVAL)?;
                if end > bo.size() as u64 {
                    return Err(EINVAL);
                }
                let mut state = self.state.lock();
                let (_, idx) = state.service_for(id)?;
                let session = &mut state.sessions[idx];
                if session.objects.len() >= MAX_OBJECTS {
                    return Err(ENOSPC);
                }
                let handle = session.next_object_id;
                session.next_object_id = handle.checked_add(1).ok_or(ENOSPC)?;
                session.objects.push((handle, bo), GFP_KERNEL)?;
                data.object_handle = handle;
                Ok(())
            }
            uapi::drm_asahi_bind_object_op_DRM_ASAHI_BIND_OBJECT_OP_UNBIND => {
                if data.range != 0 || data.offset != 0 || data.flags != 0 || data.handle != 0 {
                    return Err(EINVAL);
                }
                let mut state = self.state.lock();
                let (_, idx) = state.service_for(id)?;
                let session = &mut state.sessions[idx];
                let pos = session
                    .objects
                    .iter()
                    .position(|(h, _)| *h == data.object_handle)
                    .ok_or(ENOENT)?;
                let _ = session.objects.remove(pos);
                Ok(())
            }
            _ => Err(EINVAL),
        }
    }

    pub(crate) fn queue_create(
        &self,
        file: u64,
        data: &mut uapi::drm_asahi_queue_create,
    ) -> Result {
        if data.flags != 0 || data.priority >= uapi::drm_asahi_priority_DRM_ASAHI_PRIORITY_HIGH {
            return Err(EINVAL);
        }
        if data.usc_exec_base & UAT_PGMSK as u64 != 0 {
            return Err(EINVAL);
        }
        let mut state = self.state.lock();
        let (_, idx) = state.service_for(file)?;
        if data.vm_id != VM_ID || !state.sessions[idx].vm {
            return Err(ENOENT);
        }
        let session = &mut state.sessions[idx];
        if session.queues.len() >= MAX_QUEUES {
            return Err(ENOSPC);
        }
        let qid = session.next_queue_id;
        session.next_queue_id = qid.checked_add(1).ok_or(ENOSPC)?;
        session.queues.push((qid, data.usc_exec_base), GFP_KERNEL)?;
        data.queue_id = qid;
        Ok(())
    }

    pub(crate) fn queue_destroy(&self, file: u64, data: &uapi::drm_asahi_queue_destroy) -> Result {
        if data.pad != 0 {
            return Err(EINVAL);
        }
        let mut state = self.state.lock();
        let (service, idx) = state.service_for(file)?;
        let pos = state.sessions[idx]
            .queues
            .iter()
            .position(|(qid, _)| *qid == data.queue_id)
            .ok_or(ENOENT)?;
        if state.sessions[idx].isolated {
            if let Some(slot) = state.sessions[idx].render_slot {
                let start = Instant::<Monotonic>::now();
                loop {
                    match service.user_quiet_render(Some(slot)) {
                        Ok(()) => break,
                        Err(err) if err == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                            fsleep(Delta::from_micros(200));
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
            if let Some(cslot) = state.sessions[idx].compute_slot {
                let start = Instant::<Monotonic>::now();
                loop {
                    match service.user_quiet_compute(cslot) {
                        Ok(()) => break,
                        Err(err) if err == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                            fsleep(Delta::from_micros(200));
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
        } else if state.sessions[idx].is_resident() {
            service.user_quiet_render(None)?;
        }
        let _ = state.sessions[idx].queues.remove(pos);
        Ok(())
    }

    fn stream_bytes(base: u64, end: u64) -> Result<u64> {
        let bytes = end.checked_sub(base).ok_or(EINVAL)?;
        if base % 4 != 0 || bytes == 0 || bytes % 4 != 0 || bytes > MAX_STREAM_BYTES {
            return Err(EINVAL);
        }
        Ok(bytes)
    }

    fn g18_compute_work(payload: &[u8]) -> Result<Work> {
        if payload.len() != G18_COMPUTE_BYTES {
            return Err(EINVAL);
        }
        let command: uapi::drm_asahi_cmd_g18_compute = Reader::new(payload).read()?;
        if command.flags != 0 || command.pool_flag > 255 || command.uma_config & 0xffff != 0 {
            return Err(EINVAL);
        }
        Ok(Work::Compute {
            stream: command.cdm_ctrl_stream_base,
            bytes: Self::stream_bytes(command.cdm_ctrl_stream_base, command.cdm_ctrl_stream_end)?,
            state: ProgramState {
                rce_a5e0: command.rce_a5e0,
                rce_101d8: command.rce_101d8,
                rce_1a0d8: command.rce_1a0d8,
                channel_mode: command.channel_mode,
                uma_config: command.uma_config | JobLayout::pool_slot(),
                pool_flag: command.pool_flag as u8,
            },
        })
    }

    fn g18_render_work(payload: &[u8]) -> Result<Work> {
        if payload.len() != G18_RENDER_BYTES {
            return Err(EINVAL);
        }
        let command: uapi::drm_asahi_cmd_g18_render = Reader::new(payload).read()?;
        if command.flags & !uapi::DRM_ASAHI_G18_RENDER_NO_RASTER != 0 || command.pad != 0 {
            return Err(EINVAL);
        }
        let width = if command.width == 0 { 64 } else { command.width };
        let height = if command.height == 0 {
            64
        } else {
            command.height
        };
        if !(1..=MAX_DIMENSION).contains(&width) || !(1..=MAX_DIMENSION).contains(&height) {
            return Err(EINVAL);
        }
        Ok(Work::Render {
            width,
            height,
            rasterization_disabled: command.flags & uapi::DRM_ASAHI_G18_RENDER_NO_RASTER != 0,
            user: frame::User {
                ta_10110: command.ta_10110,
                ta_10118: command.ta_10118,
                ta_1c950: command.ta_1c950,
                ta_1c880: [command.ta_1c880_start, command.ta_1c880_end],
                fragment_15380: command.fragment_15380,
                fragment_15370: [command.fragment_15370_first, command.fragment_15370_rest],
                fragment_16460: command.fragment_16460,
                fragment_7456: command.fragment_7456,
                fragment_7472: command.fragment_7472,
                zls: frame::Zls::DEFAULT,
                fragment_varyings_mode: 0,
            },
            kernel_scratch: false,
        })
    }

    fn std_render_work(payload: &[u8], usc_exec_base: u64, scratch_gpu: u64) -> Result<Work> {
        if payload.len() > RENDER_COMMAND_BYTES {
            return Err(EINVAL);
        }
        let cmd: uapi::drm_asahi_cmd_render = Reader::new(payload).read_sized(payload.len())?;
        let allowed_flags = uapi::drm_asahi_render_flags_DRM_ASAHI_RENDER_VERTEX_SCRATCH
            | uapi::drm_asahi_render_flags_DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES
            | uapi::drm_asahi_render_flags_DRM_ASAHI_RENDER_NO_VERTEX_CLUSTERING
            | uapi::drm_asahi_render_flags_DRM_ASAHI_RENDER_DBIAS_IS_INT;
        if cmd.flags & !allowed_flags != 0 {
            return Err(EINVAL);
        }
        let width = u32::from(cmd.width_px);
        let height = u32::from(cmd.height_px);
        if !(1..=MAX_DIMENSION).contains(&width) || !(1..=MAX_DIMENSION).contains(&height) {
            return Err(EINVAL);
        }
        if cmd.vdm_ctrl_stream_base == 0 || cmd.bg.usc == 0 || cmd.eot.usc == 0 {
            return Err(EINVAL);
        }
        let scratch_off = scratch_gpu.checked_sub(CODE_BASE).ok_or(EINVAL)?;
        let vdm_start = if cmd.vdm_ctrl_stream_base >= CODE_BASE
            && cmd.vdm_ctrl_stream_base < CODE_HEAP_END
        {
            cmd.vdm_ctrl_stream_base - CODE_BASE
        } else {
            cmd.vdm_ctrl_stream_base
        };
        let bg = usc_exec_base
            .checked_add(u64::from(cmd.bg.usc))
            .ok_or(EINVAL)?;
        let partial_bg = if cmd.partial_bg.usc != 0 {
            usc_exec_base
                .checked_add(u64::from(cmd.partial_bg.usc))
                .ok_or(EINVAL)?
        } else {
            bg
        };
        let eot = usc_exec_base
            .checked_add(u64::from(cmd.eot.usc))
            .ok_or(EINVAL)?;
        let aux_fb = scratch_gpu + 0x10000;
        let dbias = if cmd.isp_dbias_base != 0 {
            cmd.isp_dbias_base
        } else {
            scratch_gpu + 0xd000
        };
        let scissor = if cmd.isp_scissor_base != 0 {
            cmd.isp_scissor_base
        } else {
            scratch_gpu + 0xe000
        };
        let vmode: u8 = ((cmd.flags & uapi::drm_asahi_render_flags_DRM_ASAHI_RENDER_NO_VERTEX_CLUSTERING != 0) as u8)
            | (((cmd.flags & uapi::drm_asahi_render_flags_DRM_ASAHI_RENDER_DBIAS_IS_INT != 0) as u8) << 1);
        let zls = frame::Zls {
            zls_ctrl: cmd.zls_ctrl,
            isp_zls_pixels: cmd.isp_zls_pixels,
            isp_bgobjdepth: if cmd.zls_ctrl != 0 || cmd.isp_bgobjdepth != 0 {
                cmd.isp_bgobjdepth
            } else {
                frame::Zls::DEFAULT.isp_bgobjdepth
            },
            isp_bgobjvals: if cmd.isp_bgobjvals != 0 {
                cmd.isp_bgobjvals
            } else {
                frame::Zls::DEFAULT.isp_bgobjvals
            },
            depth_base: cmd.depth.base,
            depth_comp_base: cmd.depth.comp_base,
            stencil_base: cmd.stencil.base,
            stencil_comp_base: cmd.stencil.comp_base,
        };
        Ok(Work::Render {
            width,
            height,
            rasterization_disabled: false,
            user: frame::User {
                ta_10110: scratch_off + 0x980,
                ta_10118: scratch_off + 0x0c0,
                ta_1c950: (1u64 << 50) | scratch_off,
                ta_1c880: [vdm_start, scratch_off + 0x980],
                fragment_15380: eot,
                fragment_15370: [bg, partial_bg],
                fragment_16460: aux_fb,
                fragment_7456: dbias,
                fragment_7472: scissor,
                zls,
                fragment_varyings_mode: vmode,
            },
            kernel_scratch: true,
        })
    }

    fn legacy_work(payload: &[u8]) -> Result<Work> {
        const TIMESTAMPS: usize = core::mem::offset_of!(uapi::drm_asahi_cmd_compute, ts);

        if payload.len() > LEGACY_COMMAND_BYTES {
            return Err(EINVAL);
        }
        let command: uapi::drm_asahi_cmd_compute =
            Reader::new(payload).read_sized(payload.len())?;
        if command.flags != 0 {
            return Err(EINVAL);
        }
        if command.helper.binary != 0
            || command.helper.cfg != 0
            || command.helper.data != 0
            || payload
                .get(TIMESTAMPS..)
                .is_some_and(|timestamps| timestamps.iter().any(|&byte| byte != 0))
        {
            return Err(EOPNOTSUPP);
        }
        let bytes = Self::stream_bytes(command.cdm_ctrl_stream_base, command.cdm_ctrl_stream_end)?;
        Ok(Work::Compute {
            stream: command.cdm_ctrl_stream_base,
            bytes,
            state: program::STATE,
        })
    }

    fn work_list(
        cmdbuf: &[u8],
        usc_exec_base: u64,
        scratch_gpu: Option<u64>,
    ) -> Result<KVec<WorkItem>> {
        let mut works = KVec::new();
        let mut cursor = 0usize;
        let mut render_count: u16 = 0;
        let mut compute_count: u16 = 0;
        while cursor < cmdbuf.len() {
            let rem = cmdbuf.get(cursor..).ok_or(EINVAL)?;
            if rem.len() < HEADER_BYTES {
                return Err(EINVAL);
            }
            let header: uapi::drm_asahi_cmd_header = Reader::new(rem).read()?;
            let size = usize::from(header.size);
            let payload_start = cursor + HEADER_BYTES;
            let payload_end = payload_start.checked_add(size).ok_or(EINVAL)?;
            let payload = cmdbuf.get(payload_start..payload_end).ok_or(EINVAL)?;
            cursor = payload_end;

            match header.cmd_type as u32 {
                uapi::drm_asahi_cmd_type_DRM_ASAHI_SET_VERTEX_ATTACHMENTS
                | uapi::drm_asahi_cmd_type_DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS
                | uapi::drm_asahi_cmd_type_DRM_ASAHI_SET_COMPUTE_ATTACHMENTS => {
                    if u32::from(header.vdm_barrier) != uapi::DRM_ASAHI_BARRIER_NONE
                        || u32::from(header.cdm_barrier) != uapi::DRM_ASAHI_BARRIER_NONE
                        || size % ATTACHMENT_BYTES != 0
                        || (size / ATTACHMENT_BYTES) > MAX_ATTACHMENTS as usize
                    {
                        return Err(EINVAL);
                    }
                    let mut r = Reader::new(payload);
                    for _ in 0..(size / ATTACHMENT_BYTES) {
                        let att: uapi::drm_asahi_attachment = r.read()?;
                        if att.pad != 0 || att.flags != 0 {
                            return Err(EINVAL);
                        }
                    }
                    continue;
                }
                _ => {}
            }

            if works.len() >= MAX_COMMANDS {
                return Err(EINVAL);
            }
            if u32::from(header.vdm_barrier) != uapi::DRM_ASAHI_BARRIER_NONE
                && header.vdm_barrier > render_count
            {
                return Err(EINVAL);
            }
            if u32::from(header.cdm_barrier) != uapi::DRM_ASAHI_BARRIER_NONE
                && header.cdm_barrier > compute_count
            {
                return Err(EINVAL);
            }

            let work = match header.cmd_type as u32 {
                uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_G18_COMPUTE => {
                    compute_count += 1;
                    Self::g18_compute_work(payload)?
                }
                uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_G18_RENDER => {
                    render_count += 1;
                    Self::g18_render_work(payload)?
                }
                uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_COMPUTE => {
                    compute_count += 1;
                    Self::legacy_work(payload)?
                }
                uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_RENDER => {
                    render_count += 1;
                    let scratch = scratch_gpu.ok_or(ENODEV)?;
                    Self::std_render_work(payload, usc_exec_base, scratch)?
                }
                _ => return Err(EINVAL),
            };
            works.push(
                WorkItem {
                    work,
                    vdm_barrier: header.vdm_barrier,
                    cdm_barrier: header.cdm_barrier,
                },
                GFP_KERNEL,
            )?;
        }
        if works.is_empty() {
            return Err(EINVAL);
        }
        Ok(works)
    }

    fn wait_in_syncs(syncs: &[SyncItem]) -> Result {
        let timeout = msecs_to_jiffies(IN_SYNC_TIMEOUT.as_millis().try_into()?).try_into()?;
        for sync in syncs {
            let Some(fence) = &sync.fence else {
                continue;
            };
            // SAFETY: `sync` holds a reference to the fence for the entire wait.
            let waited = unsafe { bindings::dma_fence_wait_timeout(fence.as_raw(), true, timeout) };
            if waited == 0 {
                return Err(ETIMEDOUT);
            }
            if waited < 0 {
                return Err(Error::from_errno(waited.try_into()?));
            }
            // SAFETY: As above.
            let status = unsafe { bindings::dma_fence_get_status(fence.as_raw()) };
            if status < 0 {
                return Err(Error::from_errno(status));
            }
        }
        Ok(())
    }

    /// Scans `cmdbuf` headers to decide which decoupled hardware slot pools (Render and/or Compute)
    /// this submission actually requires, so Compute-only submits never touch Render slots and
    /// Render-only submits never touch Compute slots.
    fn cmdbuf_needs(cmdbuf: &[u8]) -> Result<(bool, bool)> {
        let mut cursor = 0usize;
        let mut needs_render = false;
        let mut needs_compute = false;
        while cursor < cmdbuf.len() {
            let rem = cmdbuf.get(cursor..).ok_or(EINVAL)?;
            if rem.len() < HEADER_BYTES {
                return Err(EINVAL);
            }
            let header: uapi::drm_asahi_cmd_header = Reader::new(rem).read()?;
            let size = usize::from(header.size);
            cursor = cursor
                .checked_add(HEADER_BYTES)
                .and_then(|v| v.checked_add(size))
                .ok_or(EINVAL)?;
            if cursor > cmdbuf.len() {
                return Err(EINVAL);
            }
            match header.cmd_type as u32 {
                uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_RENDER
                | uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_G18_RENDER => needs_render = true,
                uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_COMPUTE
                | uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_G18_COMPUTE => needs_compute = true,
                _ => {}
            }
        }
        Ok((needs_render, needs_compute))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit(
        &self,
        dev: &Device<Bound>,
        live: &AsahiLive<'_>,
        file: u64,
        queue_id: u32,
        syncs: KVec<SyncItem>,
        in_syncs: usize,
        cmdbuf: &[u8],
    ) -> Result {
        Self::wait_in_syncs(syncs.get(..in_syncs).ok_or(EINVAL)?)?;
        let (needs_render, needs_compute) = Self::cmdbuf_needs(cmdbuf)?;

        let fence = {
            let acquire_start = Instant::<Monotonic>::now();
            loop {
                let mut state = self.state.lock();
                let (service, idx) = state.service_for(file)?;
                if !state.sessions[idx]
                    .queues
                    .iter()
                    .any(|(qid, _)| *qid == queue_id)
                {
                    return Err(ENOENT);
                }
                let render_slot = if needs_render {
                    match state.ensure_render_slot(idx, &service) {
                        Ok(slot) => slot,
                        Err(error)
                            if error == EBUSY && acquire_start.elapsed() < SLOT_ACQUIRE_TIMEOUT =>
                        {
                            drop(state);
                            fsleep(Delta::from_micros(50));
                            continue;
                        }
                        Err(error) => return Err(error),
                    }
                } else {
                    None
                };
                let compute_slot = if needs_compute {
                    match state.ensure_compute_slot(idx, &service) {
                        Ok(slot) => slot,
                        Err(error)
                            if error == EBUSY && acquire_start.elapsed() < SLOT_ACQUIRE_TIMEOUT =>
                        {
                            drop(state);
                            fsleep(Delta::from_micros(50));
                            continue;
                        }
                        Err(error) => return Err(error),
                    }
                } else {
                    None
                };
                let session = &state.sessions[idx];
                let &(_, usc_exec_base) = session
                    .queues
                    .iter()
                    .find(|(qid, _)| *qid == queue_id)
                    .ok_or(ENOENT)?;
                let scratch_gpu = service.client_scratch_gpu(render_slot).ok();
                let works = Self::work_list(cmdbuf, usc_exec_base, scratch_gpu)?;
                let scratch_range = scratch_gpu.map(|base| base..base + CLIENT_SCRATCH_BYTES);
                let is_bound = |address: u64| session.bindings.iter().any(|b| b.contains(address));
                let is_scratch = |address: u64| {
                    scratch_range
                        .as_ref()
                        .is_some_and(|r| r.start <= address && address < r.end)
                };

                for item in works.iter() {
                    match item.work {
                        Work::Compute { stream, bytes, .. } => {
                            let end = stream.checked_add(bytes).ok_or(EINVAL)?;
                            if !session.bindings.iter().any(|b| {
                                b.is_mapped() && b.range.start <= stream && end <= b.range.end
                            }) {
                                return Err(EFAULT);
                            }
                        }
                        Work::Render {
                            user,
                            kernel_scratch,
                            ..
                        } => {
                            if kernel_scratch {
                                for address in [
                                    user_gpu_address(user.ta_1c880[0]),
                                    user.fragment_15380,
                                    user.fragment_15370[0],
                                    user.fragment_15370[1],
                                ] {
                                    if !is_bound(address) {
                                        return Err(EFAULT);
                                    }
                                }
                                for address in [
                                    user.fragment_16460,
                                    user.fragment_7456,
                                    user.fragment_7472,
                                ] {
                                    if !is_scratch(address) && !is_bound(address) {
                                        return Err(EFAULT);
                                    }
                                }
                                for address in [
                                    user.zls.depth_base,
                                    user.zls.depth_comp_base,
                                    user.zls.stencil_base,
                                    user.zls.stencil_comp_base,
                                ] {
                                    if address != 0 && !is_bound(address) {
                                        return Err(EFAULT);
                                    }
                                }
                            } else {
                                let required = [
                                    user_gpu_address(user.ta_10110),
                                    user_gpu_address(user.ta_10118),
                                    user_gpu_address(user.ta_1c950 & 0xffff_ffffff),
                                    user_gpu_address(user.ta_1c880[0]),
                                    user_gpu_address(user.ta_1c880[1]),
                                    user.fragment_15380,
                                    user.fragment_15370[0],
                                    user.fragment_15370[1],
                                    user.fragment_16460,
                                    user.fragment_7456,
                                    user.fragment_7472,
                                ];
                                for address in required {
                                    if !is_bound(address) {
                                        return Err(EFAULT);
                                    }
                                }
                            }
                        }
                    }
                }

                // Wait on any cross-ioctl cross-DM barrier fence *without* holding `state` mutex
                // so unrelated clients can submit in parallel while this session synchronizes.
                let wait_jiffies =
                    msecs_to_jiffies(COMPUTE_JOB_TIMEOUT.as_millis().try_into()?).try_into()?;
                let wait_one = |fence: &ARef<dma_fence::Fence>| -> Result {
                    // SAFETY: `fence` holds a reference for the duration of the wait.
                    let waited = unsafe {
                        bindings::dma_fence_wait_timeout(fence.as_raw(), true, wait_jiffies)
                    };
                    if waited == 0 {
                        return Err(ETIMEDOUT);
                    }
                    if waited < 0 {
                        return Err(Error::from_errno(waited.try_into()?));
                    }
                    Ok(())
                };
                let mut pre_wait: Option<ARef<dma_fence::Fence>> = None;
                for item in works.iter() {
                    match item.work {
                        Work::Compute { .. } if item.vdm_barrier == 0 => {
                            if let Some(f) = session.last_render_fence.as_ref() {
                                // SAFETY: `f` is a valid dma_fence (`0` = unsignaled).
                                if unsafe { bindings::dma_fence_get_status(f.as_raw()) } == 0 {
                                    pre_wait = Some(f.clone());
                                    break;
                                }
                            }
                        }
                        Work::Render { .. } if item.cdm_barrier == 0 => {
                            if let Some(f) = session.last_compute_fence.as_ref() {
                                // SAFETY: `f` is a valid dma_fence (`0` = unsignaled).
                                if unsafe { bindings::dma_fence_get_status(f.as_raw()) } == 0 {
                                    pre_wait = Some(f.clone());
                                    break;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(f) = pre_wait {
                    drop(state);
                    wait_one(&f)?;
                    continue;
                }

                let mut last_fence: Option<ARef<dma_fence::Fence>> = None;
                let mut render_fences: KVec<ARef<dma_fence::Fence>> = KVec::new();
                let mut compute_fences: KVec<ARef<dma_fence::Fence>> = KVec::new();
                let prev_render_fence = session.last_render_fence.clone();
                let prev_compute_fence = session.last_compute_fence.clone();
                for item in works.into_iter() {
                    // Enforce cross-DM barriers (`vdm_barrier` on Compute, `cdm_barrier` on Render).
                    match item.work {
                        Work::Compute { .. } => {
                            if u32::from(item.vdm_barrier) != uapi::DRM_ASAHI_BARRIER_NONE {
                                let target = if item.vdm_barrier == 0 {
                                    prev_render_fence.as_ref()
                                } else {
                                    render_fences.get(usize::from(item.vdm_barrier - 1))
                                };
                                if let Some(f) = target {
                                    wait_one(f)?;
                                }
                            }
                        }
                        Work::Render { .. } => {
                            if u32::from(item.cdm_barrier) != uapi::DRM_ASAHI_BARRIER_NONE {
                                let target = if item.cdm_barrier == 0 {
                                    prev_compute_fence.as_ref()
                                } else {
                                    compute_fences.get(usize::from(item.cdm_barrier - 1))
                                };
                                if let Some(f) = target {
                                    wait_one(f)?;
                                }
                            }
                        }
                    }

                    let start = Instant::<Monotonic>::now();
                    let fence = loop {
                        let mut backing =
                            KVec::with_capacity(state.sessions[idx].bindings.len(), GFP_KERNEL)?;
                        for binding in state.sessions[idx].bindings.iter() {
                            backing.push(binding.clone(), GFP_KERNEL)?;
                        }
                        let ttb0 = state.sessions[idx]
                            .aspace
                            .as_ref()
                            .map_or(0, |a| a.ttb());
                        match service.user_submit(
                            dev,
                            live,
                            file,
                            ttb0,
                            render_slot,
                            compute_slot,
                            item.work,
                            backing,
                        ) {
                            Ok(fence) => break fence,
                            Err(error)
                                if error == EBUSY && start.elapsed() < SLOT_ACQUIRE_TIMEOUT =>
                            {
                                // SAFETY: `prev` is a valid dma_fence (`0` = unsignaled).
                                let waited_prev = last_fence.as_ref().is_some_and(|prev| {
                                    unsafe { bindings::dma_fence_get_status(prev.as_raw()) == 0 }
                                });
                                if waited_prev {
                                    if let Some(prev) = &last_fence {
                                        wait_one(prev)?;
                                    }
                                } else {
                                    fsleep(Delta::from_micros(50));
                                }
                            }
                            Err(error) => return Err(error),
                        }
                    };
                    match item.work {
                        Work::Render { .. } => {
                            render_fences.push(fence.clone(), GFP_KERNEL)?;
                            state.sessions[idx].last_render_fence = Some(fence.clone());
                        }
                        Work::Compute { .. } => {
                            compute_fences.push(fence.clone(), GFP_KERNEL)?;
                            state.sessions[idx].last_compute_fence = Some(fence.clone());
                        }
                    }
                    last_fence = Some(fence);
                }
                break last_fence.ok_or(EINVAL)?;
            }
        };

        for (index, mut sync) in syncs.into_iter().enumerate() {
            if index < in_syncs {
                continue;
            }
            if let Some(chain) = sync.chain_fence.take() {
                sync.syncobj.add_point(chain, &fence, sync.timeline_value);
            } else {
                sync.syncobj.replace_fence(Some(&*fence));
            }
        }
        Ok(())
    }
}
