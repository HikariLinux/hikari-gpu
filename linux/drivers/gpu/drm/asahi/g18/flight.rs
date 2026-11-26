// SPDX-License-Identifier: MIT

//! One job of the queue, from its commands to its retirement.
//!
//! The shared framework's queue keeps the commands, orders them and retires them from the
//! stamp when the event manager signals it. What is added here is what that queue does not
//! know of this firmware: the hardware queue entry, the notifier's threshold and the data
//! master.

use core::sync::atomic::{
    AtomicU32,
    Ordering::{
        Acquire,
        Release, //
    }, //
};

use kernel::{
    bindings,
    device::{Bound, Device},
    dma_fence::producer::{
        FenceContext,
        FenceOps,
        Producer, //
    },
    prelude::*,
    sync::{
        aref::ARef,
        barrier::{
            dma_mb,
            ordering::Read, //
        },
        Arc, //
    },
    time::{msecs_to_jiffies, Delta},
};

use crate::{
    alloc::Allocator,
    event::EventValue,
    fw::g18::{
        compute,
        ksm, //
    },
    fw::types::GpuArray,
    pgtable::UAT_PGSZ,
    workqueue::{
        self,
        WorkError, //
    },
};

use super::{
    channel::Channel,
    commands::{
        Config,
        Kick,
        Work, //
    },
    job::{
        encoded,
        Fixture,
        OwnedJob, //
    },
    layout::{
        JobLayout,
        Placement,
        Submission,
        PAGE, //
    },
    program::{
        self,
        OUTPUT_WORDS, //
    },
    queue::{
        self,
        Backend,
        Publication, //
    },
    service::Service,
    Mailboxes,
    Startup, //
};

const JOB_TIMEOUT: Delta = Delta::from_secs(3);
const SETTLE_TIMEOUT: Delta = Delta::from_secs(2);

/// As in every run so far, a work command starts a page.
const WORK_ALIGN: usize = UAT_PGSZ;
const COMMAND_ALIGN: usize = 8;
/// Ring entries of a job: its work command and its kick command.
const COMMANDS_PER_JOB: u32 = 2;

const PENDING: u32 = 0;
const RETIRED: u32 = 1;
const FAILED: u32 = 2;

/// What became of a submission, as the payload of its fence.
pub(super) struct Outcome(AtomicU32);

impl FenceOps for Outcome {
    const DRIVER_NAME: &'static CStr = c"asahi";
    const TIMELINE_NAME: &'static CStr = c"g18-queue";
}

pub(super) type Done = Producer<Outcome>;

impl Outcome {
    /// Whether the queue retired the submission. An error if it failed it.
    pub(super) fn retired(&self) -> Result<bool> {
        match self.0.load(Acquire) {
            PENDING => Ok(false),
            RETIRED => Ok(true),
            _ => Err(EIO),
        }
    }
}

/// A fence for one submission, and what its last command is to call when the queue is
/// through with it.
pub(super) fn tracked(
    fences: &FenceContext,
) -> Result<(
    Arc<Done>,
    impl FnOnce(Option<WorkError>) + Send + Sync + 'static,
)> {
    let outcome = Outcome(AtomicU32::new(PENDING));
    let done = Arc::new(fences.new_fence(outcome, GFP_KERNEL)?, GFP_KERNEL)?;
    let reported = done.clone();
    let report = move |error: Option<WorkError>| {
        match error {
            None => {
                reported.0.store(RETIRED, Release);
                reported.signal()
            }
            Some(error) => {
                reported.0.store(FAILED, Release);
                reported.signal_error(error.into())
            }
        };
    };
    Ok((done, report))
}

// As in the native run that relocated this program: the load sequence starts a page, the
// output and the bindings share another, and the command stream starts a third.
const INSTANCE_OUTPUT: usize = UAT_PGSZ + 0x100;
const INSTANCE_BINDINGS: usize = UAT_PGSZ + 0x200;
const INSTANCE_STREAM: usize = 2 * UAT_PGSZ;
const INSTANCE_BYTES: usize = 3 * UAT_PGSZ;
const GUARD_BYTES: usize = 16;
const GUARD: u8 = 0x6b;
const OUTPUT_BYTES: usize = OUTPUT_WORDS * 4;

const _: () = assert!(program::LOAD_BYTES <= UAT_PGSZ);
const _: () = assert!(INSTANCE_OUTPUT + OUTPUT_BYTES + GUARD_BYTES <= INSTANCE_BINDINGS);

/// What one job has to itself of the staged program: a copy of the load sequence that names
/// a copy of the bindings that names an output between guards, and the command stream that
/// dispatches that load sequence. The job's work command keeps it for as long as the
/// firmware may read the command.
pub(super) struct Instance {
    memory: GpuArray<u8>,
    gpu: u64,
    pub(super) initial: [u32; OUTPUT_WORDS],
}

impl Instance {
    /// Fills `memory`, which the GPU sees at `gpu`.
    fn new(
        mut memory: GpuArray<u8>,
        gpu: u64,
        fixture: &Fixture,
        initial: [u32; OUTPUT_WORDS],
    ) -> Result<Self> {
        let at = |offset: usize| gpu + offset as u64;
        let mut load = fixture.load;
        program::set_bindings_address(&mut load, at(INSTANCE_BINDINGS)).ok_or(EINVAL)?;
        let mut bindings = fixture.bindings;
        bindings[program::BINDINGS_OUTPUT..][..8]
            .copy_from_slice(&at(INSTANCE_OUTPUT).to_le_bytes());
        let mut stream = [0; compute::DISPATCH_BYTES];
        encoded(JobLayout::encode_stream(&mut stream, gpu))?;

        let bytes = memory.as_mut_slice();
        bytes[..load.len()].copy_from_slice(&load);
        bytes[INSTANCE_OUTPUT - GUARD_BYTES..][..OUTPUT_BYTES + 2 * GUARD_BYTES].fill(GUARD);
        for (index, word) in initial.iter().enumerate() {
            bytes[INSTANCE_OUTPUT + index * 4..][..4].copy_from_slice(&word.to_le_bytes());
        }
        bytes[INSTANCE_BINDINGS..][..bindings.len()].copy_from_slice(&bindings);
        bytes[INSTANCE_STREAM..][..stream.len()].copy_from_slice(&stream);
        Ok(Self {
            memory,
            gpu,
            initial,
        })
    }

    /// GPU address of the command stream.
    fn stream(&self) -> u64 {
        self.gpu + INSTANCE_STREAM as u64
    }

    /// GPU address of the output.
    pub(super) fn output_address(&self) -> u64 {
        self.gpu + INSTANCE_OUTPUT as u64
    }

    /// The output words as the GPU left them.
    pub(super) fn output(&self) -> [u32; OUTPUT_WORDS] {
        dma_mb(Read);
        let bytes = &self.memory.as_slice()[INSTANCE_OUTPUT..][..OUTPUT_BYTES];
        let mut words = [0; OUTPUT_WORDS];
        for (word, bytes) in words.iter_mut().zip(bytes.chunks_exact(4)) {
            *word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        words
    }

    /// Whether nothing wrote next to the output.
    pub(super) fn guards_intact(&self) -> bool {
        dma_mb(Read);
        let bytes = self.memory.as_slice();
        let guard = |start: usize| bytes[start..][..GUARD_BYTES].iter().all(|&b| b == GUARD);
        guard(INSTANCE_OUTPUT - GUARD_BYTES) && guard(INSTANCE_OUTPUT + OUTPUT_BYTES)
    }
}

/// What a job runs.
#[derive(Clone, Copy)]
pub(super) enum Program {
    /// The staged program as it is.
    Staged,
    /// A copy of the staged program with an output of its own that starts as these words.
    Own([u32; OUTPUT_WORDS]),
    /// A command stream in memory that a client owns and mapped, with the register values
    /// the client gave for its program.
    User {
        /// GPU address and length of the stream.
        stream: u64,
        bytes: u64,
        state: compute::ProgramState,
    },
}

/// A job that was published.
pub(super) struct Flight {
    pub(super) timestamp: u64,
    pub(super) stamp: compute::Stamp,
    /// The queue's write index once the job was published.
    pub(super) head: u32,
    pub(super) work: Placement,
    /// Firmware address of the kick command.
    pub(super) kick: u64,
    /// Whether an earlier work command was at the same address.
    pub(super) reused: bool,
    /// The job's own program and output, unless it runs the staged program as it is.
    pub(super) instance: Option<Arc<Instance>>,
    /// Number of flags that [`Startup::retire()`] had drained when it saw the job retired.
    pub(super) reported: Option<u32>,
    flags_before: u32,
    value: EventValue,
    done: Arc<Done>,
    // Keeps the queue's event, and so its stamp, readable while the flight exists
    _entry: workqueue::Job<Backend>,
}

impl Flight {
    pub(super) fn wait(&self) -> Result {
        let timeout = msecs_to_jiffies(JOB_TIMEOUT.as_millis().try_into()?).try_into()?;
        let fence = self.done.fence();
        // SAFETY: This flight owns the fence for the entire wait.
        let waited = unsafe { bindings::dma_fence_wait_timeout(fence.as_raw(), false, timeout) };
        if waited == 0 {
            return Err(ETIMEDOUT);
        }
        if waited < 0 {
            return Err(Error::from_errno(waited.try_into()?));
        }
        Ok(())
    }

    /// Whether the queue retired the job. An error if it failed it.
    pub(super) fn retired(&self) -> Result<bool> {
        self.done.retired()
    }

    /// The fence that signals when the queue is through with the job.
    pub(super) fn fence(&self) -> ARef<kernel::dma_fence::Fence> {
        ARef::from(self.done.fence())
    }
}

impl Channel {
    /// Builds the next job and publishes it in the queue: its commands as objects, its
    /// hardware queue entry, its ring entries, the notifier's threshold, the write index.
    /// The job counts as pending from the moment the write index moved.
    /// Nothing is published if this fails.
    pub(super) fn publish_job(
        &mut self,
        dev: &Device<Bound>,
        service: &Service,
        program: Program,
    ) -> Result<(Flight, Publication)> {
        if !service.is_accepting() {
            return Err(ENODEV);
        }
        let flags_before = service.events.drained().flags;
        let Self {
            context,
            job,
            allocators,
            scheduler,
            pending,
            ..
        } = self;
        let context = context.as_mut().ok_or(ENODEV)?;
        let job: &mut OwnedJob = job.as_mut().ok_or(ENODEV)?;
        let mut alloc = allocators.bind(dev);

        let (done, report) = tracked(&job.fences)?;
        let mut entry = job.queue.new_job(ARef::from(done.fence()))?;
        let info = entry.event_info();
        let value = info.value.next();
        let stamp = compute::Stamp {
            address: info.stamp_pointer.into(),
            firmware_address: info.fw_stamp_pointer.into(),
            slot: info.slot,
            value: value.stamp(),
        };
        let timestamp = job.started + 1;

        let instance = match program {
            Program::Own(initial) => {
                let memory = alloc
                    .gpu
                    .alloc_generic::<u8>(INSTANCE_BYTES, UAT_PGSZ, None)?;
                let memory = GpuArray::empty(memory, INSTANCE_BYTES)?;
                // SAFETY: `Startup::run()` told the scheduler space that the cluster is
                // powered before it powered it on. The space is a field of the runtime, as
                // the context is, and the runtime alone powers the cluster, so no GPU uses
                // the context after the space is gone.
                unsafe { scheduler.sync(context) }?;
                let gpu = scheduler.gpu_address(memory.gpu_va().get(), INSTANCE_BYTES)?;
                let instance = Instance::new(memory, gpu, &job.fixture, initial)?;
                Some(Arc::new(instance, GFP_KERNEL)?)
            }
            Program::Staged | Program::User { .. } => None,
        };
        let staged = (compute::DISPATCH_BYTES as u64, program::STATE);
        let (stream, (stream_bytes, state)) = match (&instance, program) {
            (Some(instance), _) => (instance.stream(), staged),
            (
                None,
                Program::User {
                    stream,
                    bytes,
                    state,
                },
            ) => (stream, (bytes, state)),
            (None, _) => (job.layout.stream.gpu.ok_or(EINVAL)?, staged),
        };

        let (layout, slot) = (&job.layout, job.slot);
        let kick = Kick::new(
            &mut alloc.shared,
            COMMAND_ALIGN,
            &job.census,
            (),
            |_va, bytes| encoded(layout.encode_kick(bytes, timestamp)),
        )?;
        let mut submission = None;
        let work = Work::new(
            &mut alloc.gpu,
            WORK_ALIGN,
            &job.census,
            instance.clone(),
            |va, bytes| {
                // SAFETY: As above. A block the allocator added for the command becomes
                // visible to the GPU here, before any address of it is used.
                unsafe { scheduler.sync(context) }?;
                let placed = Submission {
                    timestamp,
                    stamp,
                    work: Placement {
                        firmware: va,
                        gpu: Some(scheduler.gpu_address(va, compute::WORK_BYTES)?),
                        bytes: PAGE,
                    },
                    stream,
                };
                encoded(
                    layout
                        .job_with(slot, &placed, stream_bytes, state)
                        .and_then(|job| job.encode_work(&mut bytes[..])),
                )?;
                submission = Some(placed);
                Ok(())
            },
        )?;
        let submission = submission.ok_or(EINVAL)?;

        if !queue::indices(&job.ring).has_room(COMMANDS_PER_JOB) {
            return Err(EBUSY);
        }

        // Neither queue's consumer looks at an entry before the write index moves.
        let mut hardware_entry = [0; ksm::ENTRY_BYTES];
        let at = layout
            .encode_hardware_entry(&mut hardware_entry, slot, &submission)
            .map_err(|_| EINVAL)?;
        job.hardware_queue.as_mut_slice()[at..][..ksm::ENTRY_BYTES]
            .copy_from_slice(&hardware_entry);

        let kick_va = kick.gpu_va().get();
        let reused = job.work_seen.contains(&submission.work.firmware);
        if !reused {
            job.work_seen.push(submission.work.firmware, GFP_KERNEL)?;
        }
        entry.add(work, slot)?;
        entry.add_cb(kick, slot, report)?;
        entry.next_seq();
        entry.commit()?;
        let mut publication = None;
        let submitted = entry.submit()?;
        // Without this the firmware runs the job but never reports it. It compares when a
        // job finishes, so the threshold moves before the write index does.
        service.events.notifier().start_job();
        submitted.run(&mut publication);
        // The firmware can see the job from here on: it is accounted for before anything
        // else can fail.
        *pending += 1;
        job.started = timestamp;
        let publication = publication.ok_or(EINVAL)?;

        let flight = Flight {
            timestamp,
            stamp,
            head: publication.head,
            work: submission.work,
            kick: kick_va,
            reused,
            instance,
            reported: None,
            flags_before,
            value,
            done,
            _entry: entry,
        };
        Ok((flight, publication))
    }

    /// Has the firmware take the command that describes the queue's hardware queue. The
    /// command has no stamp value of its own: the queue retires it with the first job.
    pub(super) fn configure_queue(&mut self, dev: &Device<Bound>) -> Result<Publication> {
        let Self {
            job,
            allocators,
            pending,
            ..
        } = self;
        let job: &mut OwnedJob = job.as_mut().ok_or(ENODEV)?;
        let (done, report) = tracked(&job.fences)?;
        let mut entry = job.queue.new_job(ARef::from(done.fence()))?;
        let layout = &job.layout;
        let config = Config::new(
            &mut allocators.bind(dev).shared,
            COMMAND_ALIGN,
            &job.census,
            (),
            |_va, bytes| encoded(layout.encode_config(bytes)),
        )?;
        entry.add_cb(config, job.slot, report)?;
        entry.commit()?;
        let mut publication = None;
        entry.submit()?.run(&mut publication);
        // Pending like a job, until the queue retired it
        *pending += 1;
        job.config = Some(done);
        let publication = publication.ok_or(EINVAL)?;
        drop(entry);

        Ok(publication)
    }
}

impl Channel {
    pub(super) fn retire(
        &mut self,
        dev: &Device<Bound>,
        service: &Service,
        flights: &mut [Flight],
    ) -> Result<u32> {
        let last = flights.last().ok_or(EINVAL)?.value;
        if flights.iter().any(|flight| flight.reported.is_some()) {
            return Err(EINVAL);
        }
        let flags = service.events.drained().flags;
        for flight in flights.iter_mut() {
            if !flight.done.retired()? {
                return Err(EPROTO);
            }
            flight.reported = Some(flags - flight.flags_before);
        }
        let stamp = self.compute()?.queue.stamp().ok_or(EPROTO)?;
        if stamp != last {
            // The stamp is past the last job the host started
            dev_err!(
                dev,
                "g18: stamp {:#x} after job value {:#x}\n",
                stamp.stamp(),
                last.stamp()
            );
            return Err(EPROTO);
        }
        if let Some(config) = self.compute_mut()?.config.take() {
            if !config.retired()? {
                return Err(EPROTO);
            }
            self.pending -= 1;
        }
        self.pending -= flights.len() as u32;
        Ok(stamp.stamp())
    }
}

impl<'bound> Startup<'_, 'bound> {
    /// Builds the next job, publishes it and tells the data master.
    pub(super) fn start_job(
        &mut self,
        mailboxes: &mut Mailboxes<'bound>,
        own: Option<[u32; OUTPUT_WORDS]>,
    ) -> Result<Flight> {
        let program = own.map_or(Program::Staged, Program::Own);
        let (flight, publication) =
            self.channel
                .publish_job(self.runtime.dev, &self.runtime.service, program)?;
        self.announce(mailboxes, self.channel.compute()?.layout.queue, publication)?;
        Ok(flight)
    }

    pub(super) fn configure_queue(&mut self, mailboxes: &mut Mailboxes<'bound>) -> Result {
        let publication = self.channel.configure_queue(self.runtime.dev)?;
        self.announce(mailboxes, self.channel.compute()?.layout.queue, publication)?;
        self.settle()
    }

    /// Waits until the firmware consumed every announcement and every ring entry of the queue.
    fn settle(&mut self) -> Result {
        self.dm_settled()?;
        self.wait(SETTLE_TIMEOUT, |rt| {
            Ok(queue::indices(&rt.channel.compute()?.ring).is_settled())
        })
    }

    /// Waits until the queue retired every job of `flights`, which must be all that are in
    /// flight, in the order they were started. Returns the word the queue's stamp then holds.
    ///
    /// Only a flag makes the queue look at its stamp, and the queue alone decides from the
    /// stamp what is retired. One flag may retire several jobs.
    pub(super) fn retire(&mut self, flights: &mut [Flight]) -> Result<u32> {
        if self.runtime.is_faulted() {
            return Err(EIO);
        }
        if let Err(error) = flights.last().ok_or(EINVAL)?.wait() {
            if error == ETIMEDOUT {
                self.runtime.service.recover(self.runtime.dev)?;
                self.runtime.service.fault(WorkError::Timeout);
            }
            return Err(error);
        }
        if self.runtime.is_faulted() {
            return Err(EIO);
        }
        let stamp = self
            .channel
            .retire(self.runtime.dev, &self.runtime.service, flights)?;
        self.settle()?;
        // Retired commands give their memory back from the system work queue
        self.wait(SETTLE_TIMEOUT, |rt| {
            Ok(rt.channel.compute()?.census.count() == 0)
        })?;
        Ok(stamp)
    }
}
