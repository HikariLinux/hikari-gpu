// SPDX-License-Identifier: MIT

//! Invalidation of translations that the GPU coprocessors cached.
//!
//! This is the sequence the platform's own software was observed to issue when it unmaps a page
//! of the firmware window: outer-shareable invalidations in their nXS encodings. Its effect on
//! the coprocessors has not been verified from Linux.

#[cfg(not(test))]
use core::arch::asm;

/// Address bits that a single-page invalidation carries, in units of 4 KiB.
const PAGE_OPERAND: u64 = (1 << 44) - 1;

/// Operand that names the page at `va` for every address space identifier.
pub(crate) fn page_operand(va: u64) -> u64 {
    (va >> 12) & PAGE_OPERAND
}

/// Operand that names the page at `va` for address space identifier `asid` only.
pub(crate) fn context_page_operand(asid: u8, va: u64) -> u64 {
    page_operand(va) | u64::from(asid) << 48
}

/// Completes the withdrawal of the page at `va` of GPU context `context`: the same sequence as
/// [`sync_firmware_unmap()`], with the invalidation limited to that context, as observed for
/// context mappings. Its effect on the GPU has not been verified from Linux.
///
/// With `invalidate` false the invalidation itself is left out, as a control experiment.
#[cfg(not(test))]
pub(crate) fn sync_context_unmap(context: u8, va: u64, invalidate: bool) {
    // SAFETY: Barriers and TLB invalidations change no state that Rust relies on. If a CPU
    // caches a translation of its own for the same address and identifier, it only walks its
    // tables again.
    unsafe {
        asm!("dsb oshst");
        if invalidate {
            // tlbi vale1osnxs
            asm!("sys #0, c9, c1, #5, {operand}", operand = in(reg) context_page_operand(context, va));
        }
        // dsb oshnxs
        asm!(".inst 0xd503323f");
    }
}

/// Completes the withdrawal of all pages in `start..end` (stepping by `step`) of GPU context
/// `context`, issuing one leading `dsb oshst` and one trailing `dsb oshnxs` for the entire range.
#[cfg(not(test))]
pub(crate) fn sync_context_unmap_range(context: u8, start: u64, end: u64, step: u64) {
    if start >= end {
        return;
    }
    // SAFETY: Barriers and TLB invalidations change no state that Rust relies on.
    unsafe {
        asm!("dsb oshst");
        let mut page = start;
        while page < end {
            // tlbi vale1osnxs
            asm!("sys #0, c9, c1, #5, {operand}", operand = in(reg) context_page_operand(context, page));
            page += step;
        }
        // dsb oshnxs
        asm!(".inst 0xd503323f");
    }
}

/// Invalidates all cached translations and page-walk entries for ASID `context` in O(1),
/// completing a GPTBAT `ttb0` root swap for that hardware context slot.
#[cfg(not(test))]
pub(crate) fn sync_context_asid(context: u8) {
    // SAFETY: Barriers and ASID-scoped outer-shareable TLB invalidation only drop cached
    // translations for `context`.
    unsafe {
        let operand = u64::from(context) << 48;
        asm!("dsb sy");
        // tlbi aside1os
        asm!("sys #0, c8, c1, #2, {operand}", operand = in(reg) operand);
        asm!("dsb sy");
        asm!("isb");
    }
}

/// Stand-in that records its arguments, for tests that cannot execute the instructions.
#[cfg(test)]
pub(crate) static CONTEXT_UNMAPS: std::sync::Mutex<Vec<(u8, u64, bool)>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(test)]
pub(crate) fn sync_context_unmap(context: u8, va: u64, invalidate: bool) {
    CONTEXT_UNMAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((context, va, invalidate));
}

#[cfg(test)]
pub(crate) fn sync_context_unmap_range(context: u8, start: u64, end: u64, step: u64) {
    let mut page = start;
    while page < end {
        sync_context_unmap(context, page, true);
        page += step;
    }
}

#[cfg(test)]
pub(crate) fn sync_context_asid(_context: u8) {}

/// Completes the withdrawal of the firmware window page at `va`: waits for the cleared table
/// entry to be visible, invalidates the last-level translation of the page in every context,
/// and waits for that to take effect.
///
/// With `invalidate` false the invalidation itself is left out, as a control experiment.
#[cfg(not(test))]
pub(crate) fn sync_firmware_unmap(va: u64, invalidate: bool) {
    // SAFETY: Barriers and TLB invalidations change no state that Rust relies on. If a CPU
    // caches a translation of its own for the same address, it only walks its tables again.
    unsafe {
        asm!("dsb oshst");
        if invalidate {
            // tlbi vaale1osnxs
            asm!("sys #0, c9, c1, #7, {operand}", operand = in(reg) page_operand(va));
        }
        // dsb oshnxs
        asm!(".inst 0xd503323f");
    }
}
