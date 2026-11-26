// SPDX-License-Identifier: MIT

//! The two coprocessors that run the GPU firmware.

use core::sync::atomic::{
    AtomicBool,
    AtomicU32,
    AtomicU64,
    Ordering, //
};

use kernel::{
    device::{
        Bound,
        Device, //
    },
    dma::DmaAddress,
    io::{
        memremap::{
            CacheType,
            MemRemap, //
        },
        PhysAddr,
        Region,
        SysMem, //
    },
    macros::vtable,
    of::reserved_mem,
    prelude::*,
    soc::apple::rtkit,
    sync::{
        Arc,
        ArcBorrow, //
        SetOnce,
    }, //
};

use super::service::Service;
use crate::pgtable::UAT_PGSZ;
use crate::workqueue::WorkError;

pub(crate) const EP_INIT: u8 = 0x20;
pub(crate) const EP_PEER: u8 = 0x21;
const MSG_READY: u64 = 0x09 << 48;
pub(crate) const MSG_PEER_READY: u64 = 0x89 << 48;
/// Tells GFX to look at the compute data master ring.
pub(crate) const MSG_DM_DOORBELL: u64 = (0x83 << 48) | 2;
const MSG_TYPE_RX_DOORBELL: u64 = 2;

fn msg_type(msg: u64) -> u64 {
    (msg >> 48) & 0x3f
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum RoleId {
    Gfx = 0,
    Gfx1 = 1,
}

impl RoleId {
    /// Name of the mailbox of this role in the device tree.
    pub(crate) fn mailbox(self) -> &'static CStr {
        match self {
            RoleId::Gfx => c"gfx",
            RoleId::Gfx1 => c"gfx1",
        }
    }

    fn crash_region(self) -> &'static CStr {
        match self {
            RoleId::Gfx => c"gfx-crash",
            RoleId::Gfx1 => c"gfx1-crash",
        }
    }
}

/// What the host knows about one coprocessor. Shared with its RTKit callbacks.
pub(crate) struct Role {
    id: RoleId,
    /// The segment of the firmware image that the coprocessor writes its crash log to.
    crash: MemRemap,
    crash_region: reserved_mem::Region,
    ready: AtomicBool,
    crashed: AtomicBool,
    rx_doorbells: AtomicU32,
    last_doorbell: AtomicU64,
    unexpected: AtomicU32,
    service: SetOnce<Arc<Service>>,
}

impl Role {
    pub(crate) fn new(dev: &Device<Bound>, id: RoleId) -> Result<Arc<Self>> {
        let node = dev.fwnode().ok_or(EINVAL)?;
        let crash_region = reserved_mem::Region::by_name(node, id.crash_region())?;
        let size: usize = crash_region.size().try_into()?;
        if (crash_region.start() as usize | size) % UAT_PGSZ != 0 {
            dev_err!(dev, "{:?}: crash log region is not page aligned\n", id);
            return Err(EINVAL);
        }
        // SAFETY: The region is reserved memory inside the firmware image of this role. It is never
        // handed to the page allocator and has no other CPU mapping. The mapping is only handed to
        // RTKit, which reads it through `CrashLog`.
        let crash = unsafe { MemRemap::new(crash_region.start(), size, CacheType::WriteBack) }?;
        Ok(Arc::new(
            Self {
                id,
                crash,
                crash_region,
                ready: AtomicBool::new(false),
                crashed: AtomicBool::new(false),
                rx_doorbells: AtomicU32::new(0),
                last_doorbell: AtomicU64::new(0),
                unexpected: AtomicU32::new(0),
                service: SetOnce::new(),
            },
            GFP_KERNEL,
        )?)
    }

    pub(crate) fn crash_region(&self) -> reserved_mem::Region {
        self.crash_region
    }

    pub(super) fn attach(&self, service: Arc<Service>) -> Result {
        if self.service.populate(service) {
            Ok(())
        } else {
            Err(EBUSY)
        }
    }

    pub(crate) fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    /// Whether the coprocessor crashed or sent something this driver does not understand.
    pub(crate) fn is_faulted(&self) -> bool {
        self.crashed.load(Ordering::Acquire) || self.unexpected.load(Ordering::Acquire) != 0
    }

    pub(crate) fn rx_doorbells(&self) -> u32 {
        self.rx_doorbells.load(Ordering::Relaxed)
    }

    /// The most recent doorbell message, or 0 if there was none.
    pub(crate) fn last_doorbell(&self) -> u64 {
        self.last_doorbell.load(Ordering::Relaxed)
    }
}

/// The crash log segment of a role, as RTKit reads it.
pub(crate) struct CrashLog(Arc<Role>);

// SAFETY: `map()` always returns the whole `crash` mapping of the role, which `self` keeps alive
// and which maps reserved memory that is never freed. Rust code reads it only through the returned
// view. `iova()` is the physical start of that region; `shmem_map()` only creates a `CrashLog` for
// a request that names exactly this address, which is how the coprocessor refers to the segment.
unsafe impl rtkit::Buffer for CrashLog {
    fn iova(&self) -> DmaAddress {
        self.0.crash_region.start()
    }

    fn map(&self) -> SysMem<'_, Region> {
        let crash = &self.0.crash;
        // SAFETY: The mapping is page aligned, a multiple of the page size, and lives as long as
        // the role that `self` holds.
        unsafe { SysMem::new(Region::ptr_from_raw_parts_mut(crash.as_ptr(), crash.size())) }
    }
}

#[vtable]
impl rtkit::Operations for Role {
    type Data = Arc<Role>;
    type Buffer = CrashLog;

    fn recv_message(role: ArcBorrow<'_, Role>, dev: &Device<Bound>, ep: u8, msg: u64) {
        if ep == EP_INIT && msg == MSG_READY && !role.ready.swap(true, Ordering::AcqRel) {
            return;
        }
        if ep == EP_INIT && msg != MSG_READY && msg_type(msg) == MSG_TYPE_RX_DOORBELL {
            role.rx_doorbells.fetch_add(1, Ordering::Relaxed);
            role.last_doorbell.store(msg, Ordering::Relaxed);
            if let Some(service) = role.service.as_ref() {
                service.receive(dev);
            }
            return;
        }
        role.unexpected.fetch_add(1, Ordering::AcqRel);
        if let Some(service) = role.service.as_ref() {
            service.fault(WorkError::Unknown);
        }
        dev_err!(
            dev,
            "{:?}: unexpected message {:#x}:{:#x}\n",
            role.id,
            ep,
            msg
        );
    }

    fn crashed(role: ArcBorrow<'_, Role>, _crashlog: Option<&[u8]>) {
        role.crashed.store(true, Ordering::Release);
        if let Some(service) = role.service.as_ref() {
            service.fault(WorkError::NoDevice);
        }
        pr_err!("g18: {:?} firmware crashed\n", role.id);
    }

    /// The firmware names its own crash log segment. Nothing else is ever handed out.
    fn shmem_map(
        role: ArcBorrow<'_, Role>,
        dev: &Device<Bound>,
        iova: DmaAddress,
        size: usize,
    ) -> Result<CrashLog> {
        if iova != role.crash_region.start() || size > role.crash.size() {
            dev_err!(
                dev,
                "{:?}: refusing buffer request {:#x} size {:#x}\n",
                role.id,
                iova,
                size
            );
            return Err(EINVAL);
        }
        Ok(CrashLog(role.into()))
    }
}

/// Start of a reserved region as a physical address, for overlap checks.
pub(crate) fn region_range(region: &reserved_mem::Region) -> core::ops::Range<PhysAddr> {
    region.start()..region.start() + region.size()
}
