// SPDX-License-Identifier: MIT

//! A firmware work queue as the backend of the shared framework's work queue.
//!
//! The framework owns what is pending on the queue, its events and their retirement. This
//! backend owns the queue page and writes the ring and the write index; it announces nothing.
//! [`Publication`] tells the caller of `JobSubmission::run()` what to announce to the data
//! master, which can fail and which the framework's backend cannot report.

use core::mem::{
    size_of,
    MaybeUninit, //
};
use core::sync::atomic::{
    AtomicU32,
    Ordering::Relaxed, //
};

use kernel::{
    prelude::*,
    sync::{
        barrier::{
            dma_mb,
            ordering::{
                Read,
                Write, //
            }, //
        },
        Arc, //
    }, //
};

use crate::{
    alloc::{
        Allocation,
        Allocator, //
    },
    fw::{
        g18::dm,
        types::GpuObject, //
    },
    gpu,
    object::GpuStruct,
    pgtable::UAT_PGSZ,
    workqueue::{
        Published,
        QueueBackend, //
    },
};

const WORDS: usize = dm::JOB_QUEUE_BYTES / 4;

/// The part of a queue page that is not zero, as words that the firmware reads and writes
/// while the host does.
#[repr(transparent)]
pub(super) struct RawRing([AtomicU32; WORDS]);

const _: () = assert!(size_of::<RawRing>() == dm::JOB_QUEUE_BYTES);

/// The queue page. It names the list of the queue's notifier, which the owner of the
/// notifier keeps for as long as this object.
pub(super) struct Ring;

impl GpuStruct for Ring {
    type Raw<'a> = RawRing;
}

/// Queue indices as the firmware and the host left them.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(super) struct Indices {
    pub(super) done: u32,
    pub(super) seen: u32,
    pub(super) write: u32,
    /// Count of ring entries the firmware fetched since the queue was new.
    pub(super) fetched: u32,
}

impl Indices {
    /// Whether the firmware completed everything the host published.
    pub(super) fn is_settled(&self) -> bool {
        self.done == self.write && self.seen == self.write
    }

    /// Whether the ring takes `entries` more entries without its write index reaching the
    /// entry the firmware completes next.
    pub(super) fn has_room(&self, entries: u32) -> bool {
        let size = dm::RING_CAPACITY;
        (self.write + size - self.done % size) % size + entries < size
    }
}

/// A queue with an empty ring whose notifier waits in the list at `jobs`.
pub(super) fn new(
    alloc: &mut gpu::BoundKernelAllocators<'_>,
    jobs: u64,
) -> Result<Arc<GpuObject<Ring>>> {
    // A page of its own, as in every run so far: what the firmware uses of it beyond the
    // ring is not known.
    let page = alloc
        .shared
        .alloc_generic::<Ring>(UAT_PGSZ, UAT_PGSZ, None)?;
    let va = page.gpu_ptr();
    // SAFETY: The allocation is uniquely owned and unpublished, and `size()` bytes long.
    unsafe {
        page.ptr()
            .ok_or(EINVAL)?
            .cast::<u8>()
            .as_ptr()
            .write_bytes(0, page.size())
    };
    let ring = GpuObject::new_inplace(page, Ring, |_inner, raw: &mut MaybeUninit<RawRing>| {
        let mut bytes = [0; dm::JOB_QUEUE_BYTES];
        dm::encode_job_queue(&mut bytes, va, jobs);
        // SAFETY: `RawRing` is words without padding, as many as `bytes` holds, and every
        // value of them is valid.
        Ok(unsafe {
            raw.as_mut_ptr()
                .cast::<u8>()
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            raw.assume_init_mut()
        })
    })?;
    Ok(Arc::new(ring, GFP_KERNEL)?)
}

fn load(ring: &GpuObject<Ring>, offset: usize) -> u32 {
    dma_mb(Read);
    ring.with(|raw, _inner| raw.0[offset / 4].load(Relaxed))
}

pub(super) fn indices(ring: &GpuObject<Ring>) -> Indices {
    Indices {
        done: load(ring, dm::QUEUE_DONE),
        seen: load(ring, dm::QUEUE_SEEN),
        write: load(ring, dm::QUEUE_WRITE),
        fetched: load(ring, dm::QUEUE_FETCHED),
    }
}

/// What a submission left for the data master to be told.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(super) struct Publication {
    /// The queue's write index.
    pub(super) head: u32,
    /// Whether this is the first submission of the queue.
    pub(super) new: bool,
}

pub(super) struct Backend {
    ring: Arc<GpuObject<Ring>>,
}

impl Backend {
    pub(super) fn new(ring: Arc<GpuObject<Ring>>) -> Self {
        Self { ring }
    }
}

impl QueueBackend for Backend {
    type Channel = Option<Publication>;
    type Pointer = u64;

    fn pointer(&self) -> u64 {
        self.ring.gpu_va().get()
    }

    fn doneptr(&self) -> u32 {
        load(&self.ring, dm::QUEUE_DONE)
    }

    fn set_entry(&mut self, wptr: u32, va: u64) {
        let word = dm::ring_entry(wptr) / 4;
        self.ring.with(|raw, _inner| {
            raw.0[word].store(va as u32, Relaxed);
            raw.0[word + 1].store((va >> 32) as u32, Relaxed);
        });
    }

    fn publish(&mut self, channel: &mut Self::Channel, published: &Published) {
        // The firmware may be working on this queue already. It must not see the index before
        // the entries, their commands and the notifier's threshold.
        dma_mb(Write);
        self.ring
            .with(|raw, _inner| raw.0[dm::QUEUE_WRITE / 4].store(published.wptr, Relaxed));
        *channel = Some(Publication {
            head: published.wptr,
            new: published.is_new,
        });
    }

    /// Nothing: which word of this firmware's queue state the host is to keep, if any, is
    /// not known.
    fn set_freeptr(&mut self, _wptr: u32) {}

    fn dump(&self) {
        pr_info!("  {:x?}\n", indices(&self.ring));
    }
}
