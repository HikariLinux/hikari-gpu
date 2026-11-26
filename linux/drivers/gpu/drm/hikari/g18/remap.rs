// SPDX-License-Identifier: MIT

//! Replacement of a firmware window page while the firmware runs.

use kernel::prelude::*;

use crate::{
    fw::g18::dm,
    pgtable::prot::PROT_GPU_RO_FW_SHARED_RW, //
};

use super::{
    tlb,
    verdict::{
        Observation,
        Verdict, //
    },
    window::HostPage,
    Mailboxes,
    Startup, //
};

/// Words of a queue page that tell what the firmware did with it: ring entries it fetched,
/// completed and saw, and ring entries the host published.
const STATE_WORDS: [usize; 4] = [
    dm::QUEUE_FETCHED,
    dm::QUEUE_DONE,
    dm::QUEUE_SEEN,
    dm::QUEUE_WRITE,
];

impl<'bound> Startup<'_, 'bound> {
    fn queue_state(&self, page: HostPage) -> Result<[u32; 4]> {
        let window = self.runtime.window.as_ref().ok_or(ENODEV)?;
        let mut state = [0; 4];
        for (word, offset) in state.iter_mut().zip(STATE_WORDS) {
            *word = window.read32(page, offset)?;
        }
        Ok(state)
    }

    /// Withdraws the page of the consumed host queue, maps a new page with a fresh queue at
    /// the same address and has the firmware consume that one.
    ///
    /// The firmware keeps the position of a queue in the queue's own page, so it can only
    /// complete the fresh queue if it translates the address to the new page. Both pages stay
    /// allocated whatever happens.
    pub(super) fn remap_host_queue(&mut self, mailboxes: &mut Mailboxes<'bound>) -> Result {
        let old = self.runtime.queue;
        let old_before = self.queue_state(old)?;
        let invalidate = !self.runtime.skip_fw_tlbi;

        let window = self.runtime.window.as_mut().ok_or(ENODEV)?;
        let page = window.alloc_page()?;
        let mut bytes = [0; dm::QUEUE_BYTES];
        dm::encode_barrier_queue(&mut bytes, old.va());
        window.write(&page, 0, &bytes)?;
        let vacated = window.withdraw(old)?;
        tlb::sync_firmware_unmap(vacated.va(), invalidate);
        let new = window.map_at(page, vacated, PROT_GPU_RO_FW_SHARED_RW)?;
        let (old_phys, new_phys) = (window.physical(old)?, window.physical(new)?);
        self.runtime.queue = new;

        let submitted = self.submit(mailboxes, new, 1, true);
        let index = self.channel.dm_write;
        let dm = self.runtime.service.image.dm_indices()?;
        let (old_now, new_now) = (self.queue_state(old)?, self.queue_state(new)?);
        let verdict = Verdict::of(Observation {
            completed: submitted.is_ok(),
            faulted: self.runtime.is_faulted(),
            entry_consumed: dm == [index; 3],
            old_unchanged: old_now == old_before,
        });
        let result = match submitted {
            Ok(()) if !verdict.passed() => Err(EPROTO),
            other => other,
        };
        dev_info!(
            self.runtime.dev,
            "g18: remap {:#x} tlbi={}: {} ({:?}); pages {:#x}->{:#x}; ring entry {} dm {:?}; \
             fetched/done/seen/write old {:?} -> {:?}, new {:?}\n",
            new.va(),
            if invalidate { "issued" } else { "SKIPPED" },
            verdict.text(),
            result,
            old_phys,
            new_phys,
            index,
            dm,
            old_before,
            old_now,
            new_now
        );
        result
    }
}
