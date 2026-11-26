// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! Hardware fences of a queue.
//!
//! A queue runs render and compute commands on separate firmware queues, so a job can complete
//! before one submitted earlier. The hardware fences of a queue share one fence context, and the
//! scheduler's finished fences, which signal from them, share another. As fences of one context
//! must signal in sequence order, a fence here also waits for the fences created before it.

use core::ptr;
use kernel::{
    c_str,
    dma_fence::{
        producer::{
            FenceContext,
            FenceOps,
            Producer, //
        },
        Fence,
    },
    list::{
        impl_list_arc_safe,
        impl_list_item,
        List,
        ListArc,
        ListLinks, //
    },
    new_spinlock,
    prelude::*,
    sync::{
        aref::ARef,
        atomic::{
            Acquire,
            Atomic,
            Relaxed,
            Release, //
        },
        Arc,
        SetOnce,
        SpinLock,
        UniqueArc, //
    },
};

/// The payload of a job's hardware fence.
pub(crate) struct JobFence {
    // The job's outstanding `JobWork` references.
    pending: Atomic<u64>,
    // The first error recorded for the job, or zero.
    error: Atomic<i32>,
    // Whether a `JobWork` was dropped without completing.
    cancelled: Atomic<bool>,
}

impl FenceOps for JobFence {
    const DRIVER_NAME: &'static CStr = c_str!("asahi");
    const TIMELINE_NAME: &'static CStr = c_str!("queue");
}

impl JobFence {
    fn is_complete(&self) -> bool {
        self.pending.load(Acquire) == 0
    }

    fn result(&self) -> Result {
        match self.error.load(Relaxed) {
            0 if self.cancelled.load(Relaxed) => Err(ECANCELED),
            0 => Ok(()),
            error => Err(Error::from_errno(error)),
        }
    }
}

#[pin_data]
struct Entry {
    producer: Arc<Producer<JobFence>>,
    // The scheduler's finished fence for the job, once armed.
    finished: SetOnce<ARef<Fence>>,
    #[pin]
    links: ListLinks,
}

impl_list_arc_safe! {
    impl ListArcSafe<0> for Entry { untracked; }
}

impl_list_item! {
    impl ListItem<0> for Entry { using ListLinks { self.links }; }
}

impl Entry {
    fn signal(&self, result: Result) {
        match result {
            Ok(()) => self.producer.signal(),
            Err(error) => self.producer.signal_error(error),
        };
    }
}

/// The unsignalled hardware fences of a queue, oldest first.
#[pin_data]
struct Timeline {
    #[pin]
    pending: SpinLock<List<Entry>>,
}

impl Timeline {
    /// Signals the oldest fences, as long as their jobs have completed.
    fn advance(&self) {
        Self::signal_completed(&mut self.pending.lock());
    }

    /// Signals `entry` and the fences before it, cancelling the jobs that have not completed.
    fn cancel(&self, entry: &Entry) {
        let mut pending = self.pending.lock();
        if !pending.iter().any(|e| ptr::eq(&*e, entry)) {
            return;
        }
        while let Some(e) = pending.pop_front() {
            if e.producer.is_complete() {
                e.signal(e.producer.result());
            } else {
                e.signal(e.producer.result().and(Err(ECANCELED)));
            }
            if ptr::eq(&*e, entry) {
                break;
            }
        }
        Self::signal_completed(&mut pending);
    }

    fn signal_completed(pending: &mut List<Entry>) {
        while let Some(entry) = pending.pop_front() {
            if !entry.producer.is_complete() {
                pending.push_front(entry);
                break;
            }
            entry.signal(entry.producer.result());
        }
    }
}

/// Creates the hardware fences of a queue in submission order.
pub(crate) struct JobFences {
    context: FenceContext,
    timeline: Arc<Timeline>,
}

impl JobFences {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            context: FenceContext::new(),
            timeline: Arc::pin_init(
                pin_init!(Timeline {
                    pending <- new_spinlock!(List::new(), "JobFences::pending"),
                }),
                GFP_KERNEL,
            )?,
        })
    }

    /// Creates the hardware fence of the next job and returns the job's own [`JobWork`].
    ///
    /// Taking `&mut self` keeps sequence numbers in timeline order.
    pub(crate) fn new_job(&mut self) -> Result<JobWork> {
        let producer = UniqueArc::new_uninit(GFP_KERNEL)?;
        let entry = UniqueArc::new_uninit(GFP_KERNEL)?;
        let job = JobFence {
            pending: Atomic::new(1),
            error: Atomic::new(0),
            cancelled: Atomic::new(false),
        };
        // Nothing can fail once the fence has its sequence number.
        let producer: Arc<_> = producer
            .write(self.context.new_fence(job, GFP_KERNEL)?)
            .into();
        let Ok(entry) = entry.pin_init_with(pin_init!(Entry {
            producer,
            finished: SetOnce::new(),
            links <- ListLinks::new(),
        }));
        let entry = ListArc::from(entry);
        let fence = OrderedFence {
            entry: entry.clone_arc(),
            timeline: self.timeline.clone(),
        };
        self.timeline.pending.lock().push_back(entry);
        Ok(JobWork { fence, done: false })
    }

    /// Returns the hardware fence of the job whose finished fence is `finished`, while unsignalled.
    ///
    /// The scheduler ignores dependencies on finished fences of the same entity, as if its jobs
    /// completed in order. It does wait for the hardware fence, which signals only once that job
    /// and the jobs before it have completed, like the finished fence.
    pub(crate) fn hw_fence(&self, finished: &Fence) -> Option<ARef<Fence>> {
        self.timeline
            .pending
            .lock()
            .iter()
            .find(|e| e.finished.as_ref().is_some_and(|f| ptr::eq(&**f, finished)))
            .map(|e| ARef::from(e.producer.fence()))
    }
}

/// A job's hardware fence, which signals once the job and the jobs created before it on the same
/// queue have completed.
#[derive(Clone)]
pub(crate) struct OrderedFence {
    entry: Arc<Entry>,
    timeline: Arc<Timeline>,
}

impl OrderedFence {
    pub(crate) fn producer(&self) -> &Arc<Producer<JobFence>> {
        &self.entry.producer
    }

    pub(crate) fn fence(&self) -> &Fence {
        self.entry.producer.fence()
    }

    /// Records the job's finished fence, for [`JobFences::hw_fence`].
    pub(crate) fn set_finished(&self, finished: &Fence) {
        self.entry.finished.populate(finished.into());
    }

    /// Signals this fence and the fences before it, cancelling the jobs that have not completed.
    pub(crate) fn cancel(&self) {
        self.timeline.cancel(&self.entry);
    }
}

/// A reference to outstanding work of a job, such as one of its commands.
///
/// Dropping it without [`JobWork::done`] cancels the job.
pub(crate) struct JobWork {
    fence: OrderedFence,
    done: bool,
}

impl JobWork {
    pub(crate) fn fence(&self) -> &OrderedFence {
        &self.fence
    }

    /// Releases the reference, failing the job with `error` unless an earlier error did.
    pub(crate) fn done(mut self, error: Option<Error>) {
        if let Some(error) = error {
            let _ = self.job().error.cmpxchg(0, error.to_errno(), Relaxed);
        }
        self.done = true;
    }

    fn job(&self) -> &JobFence {
        &self.fence.entry.producer
    }
}

impl Clone for JobWork {
    fn clone(&self) -> Self {
        self.job().pending.fetch_add(1, Relaxed);
        Self {
            fence: self.fence.clone(),
            done: false,
        }
    }
}

impl Drop for JobWork {
    fn drop(&mut self) {
        if !self.done {
            self.job().cancelled.store(true, Relaxed);
        }
        if self.job().pending.fetch_sub(1, Release) == 1 {
            self.fence.timeline.advance();
        }
    }
}
