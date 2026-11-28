// SPDX-License-Identifier: GPL-2.0-only OR MIT
#![recursion_limit = "2048"]

//! Hikari Linux driver for Apple AGX GPUs found in Apple Silicon SoCs.

mod alloc;
mod buffer;
mod channel;
#[cfg(CONFIG_DEV_COREDUMP)]
mod crashdump;
mod debug;
mod driver;
mod event;
mod file;
mod float;
mod fw;
mod g18;
mod gem;
mod gpu;
mod hw;
mod initdata;
mod kernel_space;
mod mem;
mod microseq;
mod mmu;
mod object;
mod pgtable;
mod queue;
mod regs;
mod slotalloc;
mod util;
#[cfg(CONFIG_DRM_ASAHI_MAPLE_TREE)]
mod vm;
mod workqueue;

kernel::module_platform_driver! {
    type: driver::AsahiPlatformDriver,
    name: "hikari",
    description: "Hikari Linux AGX GPU driver for Apple Silicon SoCs",
    license: "Dual MIT/GPL",
    params: {
        debug_flags: u64 {
            default: 0,
            // permissions: 0o644,
            description: "Debug flags",
        },
        fault_control: u32 {
            default: 0xb,
            // permissions: 0,
            description: "Fault control (0x0: hard faults, 0xb: macOS default)",
        },
        initial_tvb_size: usize {
            default: 0x8,
            // permissions: 0o644,
            description: "Initial TVB size in blocks",
        },
        robust_isolation: u32 {
            default: 0,
            // permissions: 0o644,
            description: "Fully isolate GPU contexts (limits performance)",
        },
        teardown_release: u32 {
            default: 0,
            // permissions: 0o644,
            description: "Free GPU memory once the firmware stopped at unbind (experimental)",
        },
        teardown_audit_ms: u32 {
            default: 0,
            // permissions: 0o644,
            description: "Watch for GPU activity this long after the firmware stopped at unbind",
        },
        g18_userspace: u32 {
            default: 0,
            // permissions: 0o644,
            description: "G18: enable userspace GPU submissions",
        },
        g18_max_pstate: u32 {
            default: 0,
            // permissions: 0o644,
            description: "G18: maximum GPU DVFS P-state (0 = hardware max)",
        },
    },
}
