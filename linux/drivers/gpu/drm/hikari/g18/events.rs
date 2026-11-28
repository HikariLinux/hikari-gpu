// SPDX-License-Identifier: MIT

//! The events the firmware reports, handed to the driver's event manager.
//!
//! A flag names stamp slots. The owner of a slot, a work queue of the shared framework, then
//! compares the slot's stamp with what it has pending. A flag therefore says that a stamp
//! moved, never how many jobs finished: the firmware reports once its count of finished
//! jobs reaches the notifier's threshold, which may cover several jobs.

use kernel::{
    device::property::FwNode,
    device::{Bound, Device},
    new_mutex,
    prelude::*,
    sync::{Arc, Mutex}, //
};

use crate::{
    event::EventManager,
    fw::g18::event::{
        self as ring,
        RingError, //
    },
    gpu,
};

use super::{
    memory::FirmwareImage,
    notify::QueueNotifier,
    Runtime, //
};

/// Counts of what the host took out of the firmware's rings.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub(super) struct Drained {
    pub(super) events: u32,
    pub(super) flags: u32,
    /// Flags for a slot that had no owner any more: its queue had retired everything.
    pub(super) unowned: u32,
    /// Entries of rings the host does not read, given back unread.
    pub(super) telemetry: u32,
}

struct Rings {
    ring: ring::Ring,
    telemetry: KVec<ring::Reader>,
    drained: Drained,
}

/// The host's end of the firmware's rings, the event manager and the queue's notifier.
#[pin_data]
pub(super) struct Events {
    #[pin]
    rings: Mutex<Rings>,
    manager: Arc<EventManager>,
    notifier: QueueNotifier,
}

impl Events {
    /// Creates the event manager and the queue's notifier from `alloc`. `node` may list
    /// rings to keep empty as `<state offset, entries>` pairs.
    pub(super) fn new(
        node: &FwNode,
        image: &FirmwareImage,
        extra_telemetry: &[(u32, u32)],
        alloc: &mut gpu::BoundKernelAllocators<'_>,
    ) -> Result<Arc<Self>> {
        let mut telemetry = KVec::new();
        let mut seen = KVec::new();
        if node.property_present(c"hikari,telemetry-rings") {
            let count = node.property_count_elem::<u32>(c"hikari,telemetry-rings")?;
            let rings: KVec<u32> = node
                .property_read_array_vec(c"hikari,telemetry-rings", count)?
                .required_by(alloc.dev)?;
            if count % 2 != 0 {
                return Err(EINVAL);
            }
            for pair in rings.chunks_exact(2) {
                telemetry.push(image.telemetry_ring(pair[0], pair[1])?, GFP_KERNEL)?;
                seen.push(pair[0], GFP_KERNEL)?;
            }
        }
        for &(state, entries) in extra_telemetry {
            if !seen.iter().any(|&s| s == state) {
                telemetry.push(image.telemetry_ring(state, entries)?, GFP_KERNEL)?;
                seen.push(state, GFP_KERNEL)?;
            }
        }
        Arc::pin_init(
            try_pin_init!(Self {
                rings <- new_mutex!(Rings {
                    ring: image.event_ring(),
                    telemetry,
                    drained: Drained::default(),
                }, "G18 rings"),
                manager: Arc::new(EventManager::new(alloc)?, GFP_KERNEL)?,
                notifier: QueueNotifier::new(alloc)?,
            }),
            GFP_KERNEL,
        )
    }

    pub(super) fn manager(&self) -> Arc<EventManager> {
        self.manager.clone()
    }

    pub(super) fn notifier(&self) -> &QueueNotifier {
        &self.notifier
    }

    pub(super) fn drained(&self) -> Drained {
        self.rings.lock().drained
    }

    fn ring_error(dev: &Device<Bound>, error: RingError<Error>) -> Error {
        match error {
            RingError::Memory(e) => e,
            RingError::WriteIndex(index) => {
                dev_err!(dev, "g18: ring write index {}\n", index);
                EPROTO
            }
        }
    }

    /// Takes every event the firmware published and signals the owner of each flagged slot,
    /// then empties the rings the host does not read. An event other than a flag is an
    /// error, because this driver would not know what it lost.
    pub(super) fn drain(&self, dev: &Device<Bound>, image: &FirmwareImage) -> Result {
        let mut rings = self.rings.lock();
        loop {
            let event = match rings.ring.pop(image) {
                Ok(Some(event)) => event,
                Ok(None) => break,
                Err(e) => return Err(Self::ring_error(dev, e)),
            };
            rings.drained.events += 1;
            match event {
                ring::Event::Flag { firing } => {
                    rings.drained.flags += 1;
                    for slot in ring::firing_slots(firing) {
                        if self.manager.get_owner(slot).is_none() {
                            rings.drained.unowned += 1;
                        }
                        self.manager.signal(slot);
                    }
                }
                ring::Event::Other { tag, words } => {
                    dev_err!(dev, "g18: event {} {:#x?}\n", tag, words);
                    return Err(EIO);
                }
            }
        }
        Self::discard_telemetry_locked(&mut rings, dev, image).map(|_| ())
    }

    fn discard_telemetry_locked(
        rings: &mut Rings,
        dev: &Device<Bound>,
        image: &FirmwareImage,
    ) -> Result<u32> {
        let mut total = 0;
        for index in 0..rings.telemetry.len() {
            match rings.telemetry[index].discard(image) {
                Ok(entries) => {
                    rings.drained.telemetry += entries;
                    total += entries;
                }
                Err(e) => return Err(Self::ring_error(dev, e)),
            }
        }
        Ok(total)
    }

    pub(super) fn discard_telemetry(
        &self,
        dev: &Device<Bound>,
        image: &FirmwareImage,
    ) -> Result<u32> {
        Self::discard_telemetry_locked(&mut self.rings.lock(), dev, image)
    }
}

impl Runtime<'_> {
    pub(super) fn drain_events(&self) -> Result {
        self.service.drain(self.dev)
    }
}
