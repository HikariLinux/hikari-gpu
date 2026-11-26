// SPDX-License-Identifier: MIT

//! The queue's notifier: the firmware counts finished jobs in it and reports them once the
//! count reaches the threshold that the host raises for every job it starts.
//!
//! The three objects are those of the shared framework. Of the notifier only the part that
//! was read back from this firmware is relied on, and it keeps a page to itself, as in every
//! run so far: the firmware writes past the end of the type, and how far is not known.

use core::mem::{
    offset_of,
    size_of, //
};
use core::sync::atomic::{
    AtomicU32,
    Ordering::Relaxed, //
};

use kernel::prelude::*;

use crate::{
    alloc::{
        Allocation,
        Allocator, //
    },
    fw::{
        event::{
            self,
            raw, //
        },
        g18::compute,
        types::{
            Array,
            GpuObject, //
        },
    },
    gpu, inner_weak_ptr,
    object::{
        GpuStruct,
        GpuWeakPointer, //
    },
    pgtable::UAT_PGSZ,
};

/// The framework's notifier as its newest firmware version lays it out. This is not a claim
/// that G18 is that version: only the offsets below were observed on G18.
type Notifier = event::NotifierG14XV13_5;
type RawNotifier<'a> = raw::NotifierG14XV13_5<'a>;
type RawState = raw::NotifierStateG14XV13_5;

const _: () = {
    assert!(offset_of!(RawNotifier<'static>, threshold) == 0x00);
    assert!(offset_of!(RawNotifier<'static>, generation) == 0x08);
    assert!(offset_of!(RawNotifier<'static>, cur_count) == 0x0c);
    assert!(offset_of!(RawNotifier<'static>, unk_10) == 0x10);
    assert!(offset_of!(RawNotifier<'static>, state) == 0x14);
    // Private state field offsets are checked in fw::event::raw.
    assert!(offset_of!(RawState, unk_buf) == 0x94);
    assert!(size_of::<RawState>() == 0x9c);
    assert!(size_of::<RawNotifier<'static>>() == 0xb0);
    assert!(size_of::<raw::NotifierList>() == 0x18);
    assert!(offset_of!(raw::NotifierList, list_head) == 0);
    assert!(size_of::<raw::Threshold>() == 8);
    assert!(size_of::<RawNotifier<'static>>() <= UAT_PGSZ);
};

pub(super) struct QueueNotifier {
    /// Owns the threshold.
    notifier: GpuObject<Notifier>,
    list: GpuObject<event::NotifierList>,
}

impl QueueNotifier {
    /// Creates the notifier of a queue that has no job yet.
    pub(super) fn new(alloc: &mut gpu::BoundKernelAllocators<'_>) -> Result<Self> {
        let mut list = alloc.shared.new_default::<event::NotifierList>()?;
        let head = list.weak_pointer();
        list.with_mut(|raw, _inner| {
            raw.list_head.next = Some(inner_weak_ptr!(head, list_head));
        });

        let threshold = alloc.shared.new_default::<event::Threshold>()?;
        let mut state = RawState::default();
        // Zero, as in every run so far; the framework's default is all ones
        state.unk_buf = Array::new([0; 8]);
        let page = alloc
            .private
            .alloc_generic::<Notifier>(UAT_PGSZ, UAT_PGSZ, None)?;
        let ptr = page.ptr().ok_or(EINVAL)?.cast::<u8>();
        // SAFETY: The allocation is uniquely owned and unpublished. Its usable size excludes
        // allocator guards; the firmware also reads bytes beyond the known typed prefix.
        unsafe { ptr.as_ptr().write_bytes(0, page.size()) };
        let notifier = GpuObject::new_init_prealloc(
            page,
            |_ptr| init!(Notifier { threshold }),
            |inner, _ptr| {
                try_init!(RawNotifier {
                    threshold: inner.threshold.gpu_pointer(),
                    generation: AtomicU32::new(0),
                    cur_count: AtomicU32::new(0),
                    unk_10: AtomicU32::new(0x50),
                    state,
                })
            },
        )?;
        Ok(Self { notifier, list })
    }

    /// Firmware addresses for the queue page and the work commands.
    pub(super) fn completion(&self) -> compute::Completion {
        compute::Completion {
            notifier: self.notifier.gpu_va().get(),
            list: self.list.gpu_va().get(),
        }
    }

    /// Number of jobs the firmware counted as finished.
    pub(super) fn finished(&self) -> u32 {
        self.notifier
            .with(|raw, _inner| raw.cur_count.load(Relaxed))
    }

    pub(super) fn threshold_address(&self) -> u64 {
        self.notifier.threshold.gpu_va().get()
    }

    /// Tells the firmware that one more job is started. Must precede the job's publication:
    /// the firmware compares when a job finishes, and a later raise does not report it.
    pub(super) fn start_job(&self) {
        self.notifier.threshold.with(|raw, _inner| raw.increase(1));
    }
}
