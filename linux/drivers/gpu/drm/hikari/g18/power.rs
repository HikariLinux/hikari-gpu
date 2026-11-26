// SPDX-License-Identifier: MIT

//! Power switch of the GPU cluster.
//!
//! Powering the cluster on starts both coprocessors, so the driver holds the switch itself
//! instead of a power domain the bus would turn on before probe.

use kernel::{
    io::{
        mem::IoMem,
        Io,
        IoBase, //
    },
    platform,
    prelude::*,
    time::{
        delay::fsleep,
        Delta,
        Instant,
        Monotonic, //
    },
};

const BYTES: usize = 0x100;
const STATE: usize = 0x80;
const REQUEST: usize = 0x90;
const ACK: usize = 0xbc;
const STATE_MASK: u32 = 7;
const ACTIVE: u32 = 0;
const OFF: u32 = 6;

const TIMEOUT: Delta = Delta::from_millis(100);
/// How long the cluster must stay off before it counts as off.
const SETTLE: Delta = Delta::from_millis(20);

pub(crate) struct Power<'a> {
    io: IoMem<'a, BYTES>,
}

impl<'a> Power<'a> {
    pub(crate) fn new(pdev: &'a platform::Device<kernel::device::Core<'_>>) -> Result<Self> {
        let request = pdev.io_request_by_name(c"power").ok_or(EINVAL)?;
        Ok(Self {
            io: request.iomap_sized::<BYTES>()?,
        })
    }

    fn state(&self) -> u32 {
        self.io.as_view().read32(STATE) & STATE_MASK
    }

    pub(crate) fn is_off(&self) -> bool {
        self.state() == OFF
    }

    fn wait(&self, mut done: impl FnMut(&Self) -> bool) -> Result {
        let start = Instant::<Monotonic>::now();
        loop {
            let expired = start.elapsed() >= TIMEOUT;
            if done(self) {
                return Ok(());
            }
            if expired {
                return Err(ETIMEDOUT);
            }
            fsleep(Delta::from_micros(200));
        }
    }

    /// Powers the cluster on, which starts both coprocessors.
    pub(crate) fn on(&self) -> Result {
        self.io.as_view().write32(ACTIVE, REQUEST);
        self.wait(|p| p.io.as_view().read32(ACK) & 1 != 0 && p.state() == ACTIVE)
    }

    /// Powers the cluster off and confirms that it stays off.
    ///
    /// Only for coprocessors that are idle: nothing here drains work or stops them first.
    pub(crate) fn off(&self) -> Result {
        self.io.as_view().write32(OFF, REQUEST);
        self.wait(Self::is_off)?;
        fsleep(SETTLE);
        if self.is_off() {
            Ok(())
        } else {
            Err(EIO)
        }
    }
}
