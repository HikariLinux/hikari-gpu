// SPDX-License-Identifier: MIT

//! Shared firmware state and completion handling outside the probe thread.

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use kernel::{
    device::{Bound, Device},
    new_mutex,
    prelude::*,
    sync::{Arc, Completion, Mutex},
    time::{delay::fsleep, msecs_to_jiffies, Delta, Instant, Monotonic},
    workqueue::{self, impl_has_delayed_work, new_delayed_work, DelayedWork, WorkItem},
};

use crate::{driver::LiveLink, gpu::Lifecycle, workqueue::WorkError};

use super::{
    channel::Channel,
    dvfs::Dvfs,
    events::Events,
    memory::FirmwareImage,
    soak,
    user::UserHub, //
};

#[pin_data]
pub(super) struct Service {
    #[pin]
    pub(super) channel: Mutex<Channel>,
    #[pin]
    pub(super) test: Mutex<soak::State>,
    pub(super) image: FirmwareImage,
    pub(super) dvfs: Option<Dvfs>,
    pub(super) events: Arc<Events>,
    pub(super) link: Arc<LiveLink>,
    /// Where DRM clients reach this service, if the device takes user submissions.
    pub(super) user: Option<Arc<UserHub>>,
    #[pin]
    maintenance: DelayedWork<Self>,
    #[pin]
    stopped: Completion,
    active: AtomicBool,
    accepting: AtomicBool,
    faulted: AtomicBool,
    started: AtomicBool,
    stopping: AtomicBool,
    maintenance_passes: AtomicU32,
    maintenance_entries: AtomicU32,
    doorbell_drains: AtomicU32,
    recoveries: AtomicU32,
}

impl Service {
    pub(super) fn new(
        channel: Channel,
        image: FirmwareImage,
        dvfs: Option<Dvfs>,
        events: Arc<Events>,
        link: Arc<LiveLink>,
        user: Option<Arc<UserHub>>,
    ) -> Result<Arc<Self>> {
        Arc::pin_init(
            pin_init!(Self {
                channel <- new_mutex!(channel, "g18::Service::channel"),
                test <- new_mutex!(soak::State::default(), "g18::Service::test"),
                image,
                dvfs,
                events,
                link,
                user,
                maintenance <- new_delayed_work!("g18::Service::maintenance"),
                stopped <- Completion::new(),
                active: AtomicBool::new(false),
                accepting: AtomicBool::new(true),
                faulted: AtomicBool::new(false),
                started: AtomicBool::new(false),
                stopping: AtomicBool::new(false),
                maintenance_passes: AtomicU32::new(0),
                maintenance_entries: AtomicU32::new(0),
                doorbell_drains: AtomicU32::new(0),
                recoveries: AtomicU32::new(0),
            }),
            GFP_KERNEL,
        )
    }

    pub(super) fn start(&self, dev: &Device<Bound>) -> Result {
        self.active.store(true, Ordering::Release);
        self.drain(dev)
    }

    pub(super) fn is_faulted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    pub(super) fn is_accepting(&self) -> bool {
        self.accepting.load(Ordering::Acquire) && !self.is_faulted()
    }

    pub(super) fn start_maintenance(self: &Arc<Self>) -> Result {
        if self.started.swap(true, Ordering::AcqRel) {
            return Err(EALREADY);
        }
        self.clone().enqueue_maintenance()
    }

    fn enqueue_maintenance(self: Arc<Self>) -> Result {
        match workqueue::system().enqueue_delayed(self, msecs_to_jiffies(20)) {
            Ok(()) => Ok(()),
            Err(this) => {
                this.stopping.store(true, Ordering::Release);
                this.fault(WorkError::Unknown);
                Err(EBUSY)
            }
        }
    }

    pub(super) fn fault(&self, error: WorkError) {
        if !self.faulted.swap(true, Ordering::AcqRel) {
            self.events.manager().fail_all_retained(error);
        }
    }

    pub(super) fn drain(&self, dev: &Device<Bound>) -> Result {
        if self.is_faulted() {
            return Err(EIO);
        }
        self.events.drain(dev, &self.image).inspect_err(|_| {
            self.fault(WorkError::Unknown);
        })
    }

    pub(super) fn receive(&self, dev: &Device<Bound>) {
        if self.active.load(Ordering::Acquire) && !self.is_faulted() {
            self.doorbell_drains.fetch_add(1, Ordering::Relaxed);
            if let Err(error) = self.drain(dev) {
                use crate::fw::g18::ksm::DataMaster;
                dev_err!(
                    dev,
                    "g18: receive drain failed: {:?} (vdm {:?} fdm {:?} cdm {:?})\n",
                    error,
                    self.image.dm_indices_for(DataMaster::Vertex),
                    self.image.dm_indices_for(DataMaster::Fragment),
                    self.image.dm_indices_for(DataMaster::Compute),
                );
            }
        }
    }

    pub(super) fn recover(&self, dev: &Device<Bound>) -> Result {
        self.recoveries.fetch_add(1, Ordering::Relaxed);
        self.drain(dev)
    }

    pub(super) fn counters(&self) -> (u32, u32) {
        (
            self.doorbell_drains.load(Ordering::Relaxed),
            self.recoveries.load(Ordering::Relaxed),
        )
    }
}

impl_has_delayed_work! {
    impl HasDelayedWork<Self> for Service { self.maintenance }
}

impl WorkItem for Service {
    type Pointer = Arc<Self>;

    fn run(this: Arc<Self>) {
        if !this.stopping.load(Ordering::Acquire) && !this.is_faulted() {
            let result = this.link.with_bound(|dev, _| {
                let entries = this.events.discard_telemetry(dev, &this.image)?;
                this.maintenance_entries
                    .fetch_add(entries, Ordering::Relaxed);
                if this.maintenance_passes.fetch_add(1, Ordering::Relaxed) == 0 {
                    dev_info!(dev, "g18: telemetry maintenance active\n");
                }
                Ok(())
            });
            if let Err(error) = result {
                this.stopping.store(true, Ordering::Release);
                if error != ENODEV {
                    this.fault(WorkError::Unknown);
                    pr_err!("g18: telemetry maintenance failed: {:?}\n", error);
                }
            }
        }
        if !this.stopping.load(Ordering::Acquire) && !this.is_faulted() {
            this.maintain_user();
            this.run_test();
        }
        if this.stopping.load(Ordering::Acquire) || this.is_faulted() {
            if this.is_faulted() {
                this.dump_diag();
            }
            this.cancel_test(if this.is_faulted() { EIO } else { ENODEV });
            pr_info!(
                "g18: telemetry maintenance stopped: passes {}, entries {}\n",
                this.maintenance_passes.load(Ordering::Relaxed),
                this.maintenance_entries.load(Ordering::Relaxed),
            );
            this.stopped.complete_all();
            return;
        }
        let _ = this.enqueue_maintenance();
    }
}

impl Lifecycle for Service {
    fn is_crashed(&self) -> bool {
        self.is_faulted()
    }

    fn close_admission(&self) {
        let channel = self.channel.lock();
        self.accepting.store(false, Ordering::Release);
        pr_info!(
            "g18: admission closed: pending {}, announced {}, submitted_idle {}\n",
            channel.pending,
            channel.announced,
            self.events.manager().submitted_idle()
        );
    }

    fn drain(&self, timeout: Delta) -> bool {
        let start = Instant::<Monotonic>::now();
        while !self.events.manager().submitted_idle() || !self.channel.lock().is_idle() {
            if start.elapsed() > timeout {
                return false;
            }
            fsleep(Delta::from_millis(10));
        }
        true
    }

    fn detach(&self) {
        if let Some(hub) = &self.user {
            hub.detach();
        }
        self.close_admission();
        self.stopping.store(true, Ordering::Release);
        if self.started.load(Ordering::Acquire) {
            self.stopped.wait_for_completion();
        }
        if !self.events.manager().submitted_idle() {
            self.fault(WorkError::NoDevice);
        }
    }
}
