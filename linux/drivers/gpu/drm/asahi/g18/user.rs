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
        compute::{self, ProgramState},
        ksm::DataMaster,
        render::MAX_DIMENSION,
    },
    gem,
    pgtable::UAT_PGMSK,
    util::{AnyBitPattern, Reader},
    workqueue::WorkError,
};

use super::{
    channel::Channel,
    context::GpuContext,
    flight::{Flight, Program},
    frame,
    layout::JobLayout,
    program,
    render_job::{CLIENT_SLOTS, USER_CODE_END},
    render_layout::{user_gpu_address, CODE_BASE},
    render_submit::RenderFlight,
    role::{EP_PEER, MSG_DM_DOORBELL},
    service::Service,
};

const GENERATION: u32 = 18;
const CHIP_ID: u32 = 0x8152;

const VM_ID: u32 = 1;
const QUEUE_ID: u32 = 1;

const APERTURE_BYTES: u64 = 1 << 30;
const APERTURE_FIRST: u64 = 0x20_0000_0000;
const APERTURE_STEP: u64 = 0x10_0000_0000;
const APERTURE_LIMIT: u64 = 0x70_0000_0000;
const RENDER_USER_BASE: u64 = 0x100_0000_0000;

const MAX_BOUND_BYTES: u64 = 256 << 20;
const MAX_BINDINGS: usize = 128;
const MAX_FLIGHTS: usize = 16;
const MAX_STREAM_BYTES: u64 = 64 << 10;

const JOB_TIMEOUT: Delta = Delta::from_secs(5);
const CLOSE_TIMEOUT: Delta = Delta::from_secs(6);
const IN_SYNC_TIMEOUT: Delta = Delta::from_secs(10);

const HEADER_BYTES: usize = core::mem::size_of::<uapi::drm_asahi_cmd_header>();
const G18_COMPUTE_BYTES: usize = core::mem::size_of::<uapi::drm_asahi_cmd_g18_compute>();
const G18_RENDER_BYTES: usize = core::mem::size_of::<uapi::drm_asahi_cmd_g18_render>();
const LEGACY_COMMAND_BYTES: usize = core::mem::size_of::<uapi::drm_asahi_cmd_compute>();

const _: () = assert!(G18_COMPUTE_BYTES == 64);
const _: () = assert!(G18_RENDER_BYTES == 104);

// SAFETY: The commands hold integers only and have no padding.
unsafe impl AnyBitPattern for uapi::drm_asahi_cmd_g18_compute {}
unsafe impl AnyBitPattern for uapi::drm_asahi_cmd_g18_render {}

const fn max_usize(a: usize, b: usize) -> usize {
    if a > b {
        a
    } else {
        b
    }
}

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
    Render(RenderFlight),
}

impl FlightKind {
    fn retired(&self) -> Result<bool> {
        match self {
            Self::Compute(flight) => flight.retired(),
            Self::Render(flight) => flight.retired(),
        }
    }

    fn pending_count(&self) -> u32 {
        match self {
            Self::Compute(_) => 1,
            Self::Render(_) => 2,
        }
    }

    fn ring_ticket(&self) -> Option<u64> {
        match self {
            Self::Compute(_) => None,
            Self::Render(flight) => Some(flight.ring_ticket()),
        }
    }

    fn client_slot(&self) -> Option<usize> {
        match self {
            Self::Compute(_) => None,
            Self::Render(flight) => flight.client_index(),
        }
    }
}

pub(super) struct UserFlight {
    kind: FlightKind,
    started: Instant<Monotonic>,
    _backing: KVec<Arc<Binding>>,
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
                    let client_slot = self.user[index].kind.client_slot();
                    if let Some(ticket) = ring_ticket {
                        if let Some(render) = self.render.as_mut() {
                            render.retire_ring_lease(client_slot, ticket)?;
                            let queues = match client_slot {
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
                    }
                    self.pending = self.pending.checked_sub(pending_sub).ok_or(EPROTO)?;
                }
                Ok(false) => {
                    if self.user[index].started.elapsed() > JOB_TIMEOUT && error.is_ok() {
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
            let channel = self.channel.lock();
            if let Some(render) = channel.render.as_ref() {
                let (drains, recoveries) = self.counters();
                pr_err!(
                    "g18: timeout diag: pending {} announced {} drains {} rec {} vdm {:?} fdm {:?}\n",
                    channel.pending,
                    channel.announced,
                    drains,
                    recoveries,
                    self.image.dm_indices_for(DataMaster::Vertex),
                    self.image.dm_indices_for(DataMaster::Fragment),
                );
                for (ci, c) in render.clients.iter().enumerate() {
                    pr_err!(
                        "g18: client {} (ctx {} pb {} ts {}): ta {:?} frag {:?} fin {}\n",
                        ci,
                        c.context_slot,
                        c.parameter_id,
                        c.next_timestamp,
                        super::queue::indices(&c.queues[0].ring),
                        super::queue::indices(&c.queues[1].ring),
                        c.notifier.finished(),
                    );
                }
            }
            drop(channel);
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

    fn user_map(
        &self,
        client_slot: Option<usize>,
        binding: &Binding,
        segments: &[(PhysAddr, usize)],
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
            match unsafe { context.map_segments(binding.range.start, segments) } {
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

    fn user_quiet(&self, client_slot: Option<usize>) -> Result {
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
                        .any(|j| j.kind.client_slot() == Some(ci)),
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
                        .any(|j| j.kind.client_slot() == Some(ci)),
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

    fn user_submit(
        &self,
        dev: &Device<Bound>,
        live: &AsahiLive<'_>,
        client_slot: Option<usize>,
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
                        Work::Render {
                            width,
                            height,
                            rasterization_disabled,
                            user,
                        } => {
                            let (flight, publications, queues, ids) = match channel
                                .publish_render_frame(
                                    dev,
                                    self,
                                    client_slot,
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
    client_slot: Option<usize>,
    vm: bool,
    queue: bool,
    bindings: KVec<Arc<Binding>>,
    bound: u64,
}

impl Session {
    fn keep_mapped(&mut self) {
        let (mut kept, mut bound) = (0, 0);
        for index in 0..self.bindings.len() {
            if self.bindings[index].is_mapped() {
                let range = &self.bindings[index].range;
                bound += range.end - range.start;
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
    /// Bindings orphaned by a faulted session; kept until `UserHub::settle()`.
    orphaned: KVec<Arc<Binding>>,
    /// Client slots permanently poisoned by a faulted session.
    poisoned_slots: [bool; CLIENT_SLOTS],
}

impl State {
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
    ) -> bool {
        if range.start >= aperture.start && range.end <= aperture.end {
            return true;
        }
        if let Some(render_end) = render_end {
            if range.start >= CODE_BASE && range.end <= USER_CODE_END {
                return true;
            }
            if range.start >= RENDER_USER_BASE && range.end <= render_end {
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
    pub(crate) const CMDBUF_MAX: usize = HEADER_BYTES
        + max_usize(
            max_usize(G18_COMPUTE_BYTES, G18_RENDER_BYTES),
            LEGACY_COMMAND_BYTES,
        );
    pub(crate) const SYNCS_MAX: u32 = 16;

    pub(crate) fn new() -> Result<Arc<Self>> {
        Arc::pin_init(
            pin_init!(Self {
                state <- new_mutex!(
                    State {
                        service: None,
                        aperture: None,
                        render_end: None,
                        sessions: KVec::new(),
                        orphaned: KVec::new(),
                        poisoned_slots: [false; CLIENT_SLOTS],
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
        let (service, sessions, orphaned) = {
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
            // Compute shares the host context: require CAP_SYS_ADMIN and one client at a time.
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
                    client_slot: None,
                    vm: false,
                    queue: false,
                    bindings: KVec::new(),
                    bound: 0,
                },
                GFP_KERNEL,
            )?;
            return Ok(());
        }

        // Isolated multi-client render mode: allocate one of CLIENT_SLOTS free hardware contexts.
        let mut chosen = None;
        for slot in 0..CLIENT_SLOTS {
            if !state.poisoned_slots[slot]
                && !state
                    .sessions
                    .iter()
                    .any(|s| s.client_slot == Some(slot))
            {
                chosen = Some(slot);
                break;
            }
        }
        let slot = chosen.ok_or(EBUSY)?;
        state.sessions.push(
            Session {
                file,
                client_slot: Some(slot),
                vm: false,
                queue: false,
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
        let Some(service) = state.service.clone() else {
            let _ = state.orphaned.reserve(session.bindings.len(), GFP_KERNEL);
            for b in session.bindings.into_iter() {
                let _ = state.orphaned.push(b, GFP_KERNEL);
            }
            return;
        };
        let start = Instant::<Monotonic>::now();
        let quiet = loop {
            match service.user_quiet(session.client_slot) {
                Ok(()) => break true,
                Err(error) if error == EBUSY && start.elapsed() < CLOSE_TIMEOUT => {
                    fsleep(Delta::from_millis(5));
                }
                Err(_) => break false,
            }
        };
        let unmapped = quiet
            && (!session.vm || service.user_unmap(session.client_slot, &session.bindings).is_ok());
        if !unmapped {
            pr_err!("g18: client closed with GPU work or mappings left\n");
            service.fault(WorkError::Timeout);
            if let Some(slot) = session.client_slot {
                state.poisoned_slots[slot] = true;
            }
        }
        if session.vm {
            service.destroy_client_vm(session.client_slot, !unmapped);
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
        Ok(uapi::drm_asahi_params_global {
            features: if render_end.is_some() { 1 } else { 0 },
            gpu_generation: GENERATION,
            gpu_variant: 0,
            gpu_revision: 0,
            chip_id: CHIP_ID,
            num_dies: 1,
            num_clusters_total: 0,
            num_cores_per_cluster: 0,
            max_frequency_khz: 0,
            core_masks: [0; uapi::DRM_ASAHI_MAX_CLUSTERS as usize],
            vm_start: aperture.start,
            vm_end: aperture.end,
            vm_kernel_min_size: 0,
            max_commands_per_submission: 1,
            max_attachments: 0,
            command_timestamp_frequency_hz: 0,
        })
    }

    pub(crate) fn vm_create(&self, file: u64, data: &mut uapi::drm_asahi_vm_create) -> Result {
        if data.pad != 0 || data.kernel_start != 0 || data.kernel_end != 0 {
            return Err(EINVAL);
        }
        let mut state = self.state.lock();
        let (service, idx) = state.service_for(file)?;
        state.aperture(&service)?;
        if state.sessions[idx].vm {
            return Err(EBUSY);
        }
        let client_slot = state.sessions[idx].client_slot;
        service.create_client_vm(client_slot)?;
        state.sessions[idx].vm = true;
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
        if state.sessions[idx].queue {
            return Err(EBUSY);
        }
        let client_slot = state.sessions[idx].client_slot;
        let result = service.user_unmap(client_slot, &state.sessions[idx].bindings);
        state.sessions[idx].keep_mapped();
        result?;
        service.destroy_client_vm(client_slot, false);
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

        let read_write = uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_READ
            | uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_WRITE;
        if op.flags & !(read_write | uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_SINGLE_PAGE) != 0 {
            return Err(EINVAL);
        }
        if op.flags != read_write {
            return Err(EOPNOTSUPP);
        }
        let bo = gem::Object::lookup_handle(file, op.handle)?;
        let end = op.offset.checked_add(op.range).ok_or(EINVAL)?;
        if end > bo.size() as u64 {
            return Err(EINVAL);
        }

        let mut state = self.state.lock();
        let (service, idx) = state.service_for(id)?;
        if vm_id != VM_ID || !state.sessions[idx].vm {
            return Err(ENOENT);
        }
        let (aperture, render_end) = state.aperture(&service)?;
        if !state.range_allowed(&range, &aperture, render_end) {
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
        if session.bindings.len() >= MAX_BINDINGS || session.bound + op.range > MAX_BOUND_BYTES {
            return Err(ENOSPC);
        }
        session.bindings.reserve(1, GFP_KERNEL)?;
        let client_slot = session.client_slot;

        let pin = Pin::new(&bo)?;
        let segments = Self::segments(dev, &bo, op.offset as usize, op.range as usize)?;
        let binding = Arc::new(
            Binding {
                range,
                mapped: AtomicBool::new(false),
                pin: ManuallyDrop::new(pin),
            },
            GFP_KERNEL,
        )?;
        let mapped = service.user_map(client_slot, &binding, &segments);
        if binding.is_mapped() {
            state.sessions[idx].bindings.push(binding, GFP_KERNEL)?;
            state.sessions[idx].bound += op.range;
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
        let client_slot = state.sessions[idx].client_slot;
        let pos = state.sessions[idx]
            .bindings
            .iter()
            .position(|b| b.range == range)
            .ok_or(EINVAL)?;
        let result = service.user_unmap(
            client_slot,
            core::slice::from_ref(&state.sessions[idx].bindings[pos]),
        );
        state.sessions[idx].keep_mapped();
        result
    }

    pub(crate) fn queue_create(
        &self,
        file: u64,
        data: &mut uapi::drm_asahi_queue_create,
    ) -> Result {
        if data.flags != 0 || data.priority >= uapi::drm_asahi_priority_DRM_ASAHI_PRIORITY_HIGH {
            return Err(EINVAL);
        }
        if data.usc_exec_base != 0 {
            return Err(EOPNOTSUPP);
        }
        let mut state = self.state.lock();
        let (_, idx) = state.service_for(file)?;
        if data.vm_id != VM_ID || !state.sessions[idx].vm {
            return Err(ENOENT);
        }
        if state.sessions[idx].queue {
            return Err(EBUSY);
        }
        state.sessions[idx].queue = true;
        data.queue_id = QUEUE_ID;
        Ok(())
    }

    pub(crate) fn queue_destroy(&self, file: u64, data: &uapi::drm_asahi_queue_destroy) -> Result {
        if data.pad != 0 {
            return Err(EINVAL);
        }
        let mut state = self.state.lock();
        let (service, idx) = state.service_for(file)?;
        if data.queue_id != QUEUE_ID || !state.sessions[idx].queue {
            return Err(ENOENT);
        }
        let client_slot = state.sessions[idx].client_slot;
        service.user_quiet(client_slot)?;
        state.sessions[idx].queue = false;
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
            },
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
        if command.sampler_count != 0
            || command.sampler_heap != 0
            || command.helper.binary != 0
            || command.helper.cfg != 0
            || command.helper.data != 0
            || payload
                .get(TIMESTAMPS..)
                .is_some_and(|timestamps| timestamps.iter().any(|&byte| byte != 0))
        {
            return Err(EOPNOTSUPP);
        }
        let bytes = Self::stream_bytes(command.cdm_ctrl_stream_base, command.cdm_ctrl_stream_end)?;
        if bytes != compute::DISPATCH_BYTES as u64 {
            return Err(EINVAL);
        }
        Ok(Work::Compute {
            stream: command.cdm_ctrl_stream_base,
            bytes,
            state: program::STATE,
        })
    }

    fn work(cmdbuf: &[u8]) -> Result<Work> {
        let header: uapi::drm_asahi_cmd_header = Reader::new(cmdbuf).read()?;
        let payload = &cmdbuf[HEADER_BYTES..];
        if payload.len() != header.size as usize {
            return Err(EINVAL);
        }
        for barrier in [header.vdm_barrier, header.cdm_barrier] {
            if barrier != 0 && u32::from(barrier) != uapi::DRM_ASAHI_BARRIER_NONE {
                return Err(EINVAL);
            }
        }
        match header.cmd_type as u32 {
            uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_G18_COMPUTE => Self::g18_compute_work(payload),
            uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_G18_RENDER => Self::g18_render_work(payload),
            uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_COMPUTE => Self::legacy_work(payload),
            uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_RENDER
            | uapi::drm_asahi_cmd_type_DRM_ASAHI_SET_VERTEX_ATTACHMENTS
            | uapi::drm_asahi_cmd_type_DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS
            | uapi::drm_asahi_cmd_type_DRM_ASAHI_SET_COMPUTE_ATTACHMENTS => Err(EOPNOTSUPP),
            _ => Err(EINVAL),
        }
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
        let work = Self::work(cmdbuf)?;
        Self::wait_in_syncs(syncs.get(..in_syncs).ok_or(EINVAL)?)?;

        let fence = {
            let state = self.state.lock();
            let (service, idx) = state.service_for(file)?;
            let session = &state.sessions[idx];
            if queue_id != QUEUE_ID || !session.queue {
                return Err(ENOENT);
            }
            match work {
                Work::Compute { stream, bytes, .. } => {
                    let end = stream.checked_add(bytes).ok_or(EINVAL)?;
                    if !session
                        .bindings
                        .iter()
                        .any(|b| b.is_mapped() && b.range.start <= stream && end <= b.range.end)
                    {
                        return Err(EFAULT);
                    }
                }
                Work::Render { user, .. } => {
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
                        if !session.bindings.iter().any(|b| b.contains(address)) {
                            return Err(EFAULT);
                        }
                    }
                }
            }
            let mut backing = KVec::with_capacity(session.bindings.len(), GFP_KERNEL)?;
            for binding in session.bindings.iter() {
                backing.push(binding.clone(), GFP_KERNEL)?;
            }
            service.user_submit(dev, live, session.client_slot, work, backing)?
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
