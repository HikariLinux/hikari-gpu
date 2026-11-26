// SPDX-License-Identifier: MIT

//! Registers of the hardware scheduler that the host writes itself.

use kernel::{
    io::{
        mem::IoMem,
        Io,
        IoBase, //
    },
    platform,
    prelude::*, //
};

use crate::fw::g18::ksm::{
    hardware_config,
    DataMaster, //
};

const BYTES: usize = 0x3000;
const CONFIG: usize = 0x0000;
const ENABLED: usize = 0x2800;
const ENABLE: usize = 0x2830;
const QUEUES: usize = 64;
const CONFIG_ENABLED: u64 = 1;

pub(crate) struct Ksm<'a> {
    io: IoMem<'a, BYTES>,
}

impl<'a> Ksm<'a> {
    pub(crate) fn new(pdev: &'a platform::Device<kernel::device::Core<'_>>) -> Result<Self> {
        let request = pdev.io_request_by_name(c"ksm").ok_or(EINVAL)?;
        Ok(Self {
            io: request.iomap_sized::<BYTES>()?,
        })
    }

    /// Points hardware queue `id` at the queue at GPU address `gpu_address` and enables it.
    ///
    /// The firmware must already have accepted the configuration command for the same queue.
    pub(crate) fn configure(
        &self,
        id: usize,
        gpu_address: u64,
        priority: u8,
        data_master: DataMaster,
    ) -> Result {
        if id >= QUEUES {
            return Err(EINVAL);
        }
        let config = hardware_config(gpu_address, priority, data_master).map_err(|_| EINVAL)?;
        let io = self.io.as_view();
        let readback = io.try_read64(CONFIG + id * 8)?;
        let enabled = io.try_read64(ENABLED)?;
        if enabled & (1 << id) != 0 {
            if readback != config | CONFIG_ENABLED {
                return Err(EBUSY);
            }
            pr_info!("g18: KSM queue {} reuses firmware configuration {:#x}\n", id, readback);
            return Ok(());
        }
        io.try_write64(config, CONFIG + id * 8)?;
        io.try_write64(1 << id, ENABLE)?;
        let readback = io.try_read64(CONFIG + id * 8)?;
        let enabled = io.try_read64(ENABLED)?;
        if readback != config | CONFIG_ENABLED || enabled & (1 << id) == 0 {
            pr_err!(
                "g18: KSM config {:#x} reads {:#x}, enabled {:#x}\n",
                config,
                readback,
                enabled
            );
            return Err(EIO);
        }
        Ok(())
    }
}
