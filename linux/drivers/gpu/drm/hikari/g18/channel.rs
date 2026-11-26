// SPDX-License-Identifier: MIT

//! Mutable submission state, independent of a platform binding reference.

use kernel::prelude::*;

use crate::gpu;

use super::{
    context::GpuContext, job::OwnedJob, kspace::SchedulerSpace, queue, render_job::RenderJob,
    user::UserFlight,
};

pub(super) struct Rings([Option<queue::Indices>; 2]);

impl core::fmt::Debug for Rings {
    fn fmt(&self, out: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.0 {
            [Some(indices), None] => core::fmt::Debug::fmt(&indices, out),
            _ => core::fmt::Debug::fmt(&self.0, out),
        }
    }
}

pub(super) struct Channel {
    pub(super) context: Option<GpuContext>,
    pub(super) job: Option<KBox<OwnedJob>>,
    pub(super) render: Option<KBox<RenderJob>>,
    pub(super) dm_write: u32,
    pub(super) render_dm_write: [u32; 2],
    pub(super) announced: u32,
    pub(super) allocators: KBox<gpu::KernelAllocators>,
    pub(super) scheduler: SchedulerSpace,
    pub(super) pending: u32,
    /// Jobs of the DRM client that the queue has not been seen to retire, oldest first.
    pub(super) user: KVec<UserFlight>,
}

impl Channel {
    pub(super) fn compute(&self) -> Result<&OwnedJob> {
        self.job.as_deref().ok_or(ENODEV)
    }

    pub(super) fn compute_mut(&mut self) -> Result<&mut OwnedJob> {
        self.job.as_deref_mut().ok_or(ENODEV)
    }

    pub(super) fn started(&self) -> u64 {
        self.job.as_ref().map_or_else(
            || self.render.as_ref().map_or(0, |render| render.started * 2),
            |job| job.started,
        )
    }

    pub(super) fn live(&self) -> u32 {
        self.job.as_ref().map_or_else(
            || {
                self.render
                    .as_ref()
                    .map_or(0, |render| render.census.count())
            },
            |job| job.census.count(),
        )
    }

    pub(super) fn rings(&self) -> [Option<queue::Indices>; 2] {
        if let Some(job) = &self.job {
            return [Some(queue::indices(&job.ring)), None];
        }
        self.render.as_ref().map_or([None; 2], |render| {
            render
                .queues
                .each_ref()
                .map(|queue| Some(queue::indices(&queue.ring)))
        })
    }

    pub(super) fn debug_rings(&self) -> Rings {
        Rings(self.rings())
    }

    pub(super) fn settled(&self) -> bool {
        self.job
            .as_ref()
            .is_some_and(|job| queue::indices(&job.ring).is_settled() && job.census.count() == 0)
            || self.render.as_deref().is_some_and(RenderJob::settled)
    }

    pub(super) fn is_idle(&self) -> bool {
        self.pending == 0 && self.announced == 0
    }
}
