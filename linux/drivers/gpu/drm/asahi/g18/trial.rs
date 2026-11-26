// SPDX-License-Identifier: MIT

//! The jobs this driver runs on its queue when it starts, and what it checks of them.
//!
//! First the jobs that run the staged program as it is, one at a time, each after the first
//! with a new output page mapped in place of the previous one. Then the phases the device
//! tree lists: jobs with a program and an output of their own, several in flight at a time.

use kernel::prelude::*;

use crate::{
    fw::g18::ksm::DataMaster,
    pgtable::{
        prot::PROT_GPU_RO_FW_SHARED_RW,
        UAT_PGSZ, //
    },
};

use super::{
    job::{
        words,
        Phase, //
    },
    program::{
        self,
        OUTPUT_WORDS, //
    },
    queue,
    verdict::{
        Observation,
        Verdict, //
    },
    window::HostPage,
    Mailboxes,
    Stage, //
    Startup,
};

/// Batches of a phase that get a line of their own in the log.
const BATCH_LINES: u32 = 4;

/// What a phase did, for its line in the log.
#[derive(Default)]
struct Tally {
    jobs: u32,
    first: u64,
    last: u64,
    stamp: u32,
    new: u32,
    reused: u32,
    /// Jobs observed complete after more than one flag since their publication.
    later: u32,
}

impl<'bound> Startup<'_, 'bound> {
    fn job_words(&self, page: HostPage, offset: usize) -> Result<[u32; OUTPUT_WORDS]> {
        let window = self.runtime.window.as_ref().ok_or(ENODEV)?;
        words(|at| window.read32(page, offset + at))
    }

    /// The output of the staged program.
    pub(super) fn output(&self) -> Result<[u32; OUTPUT_WORDS]> {
        if let Some(render) = &self.channel.render {
            return match render.output {
                Some(output) => self.job_words(output, 0),
                None => Ok([0; OUTPUT_WORDS]),
            };
        }
        self.job_words(
            self.channel.compute()?.output,
            self.channel.compute()?.output_offset,
        )
    }

    /// Number of jobs after the first that run the staged program as it is.
    pub(super) fn further_jobs(&self) -> usize {
        self.channel.job.as_ref().map_or(0, |job| job.further.len())
    }

    pub(super) fn phases(&self) -> usize {
        self.channel.job.as_ref().map_or(0, |job| job.phases.len())
    }

    fn staged_output_untouched(&self) -> Result {
        if words(|at| {
            self.runtime
                .service
                .image
                .read32(self.channel.compute()?.staged_output + at)
        })? != self.channel.compute()?.staged_words
        {
            return Err(EPROTO);
        }
        Ok(())
    }

    /// Configures the queue's hardware queue, runs the first job and checks that its result
    /// landed in the host's page only.
    pub(super) fn run_job(&mut self, mailboxes: &mut Mailboxes<'bound>) -> Result {
        self.runtime.stage = Stage::QueueConfig;
        self.configure_queue(mailboxes)?;

        self.runtime.stage = Stage::Ksm;
        let hardware_queue = self
            .channel
            .compute()?
            .layout
            .queue_config()
            .map_err(|_| EINVAL)?;
        self.runtime.ksm.configure(
            hardware_queue.id.into(),
            hardware_queue.gpu_address,
            hardware_queue.priority,
            DataMaster::Compute,
        )?;

        self.runtime.stage = Stage::Job;
        let mut flight = [self.start_job(mailboxes, None)?];
        let stamp = flight[0].stamp;
        dev_info!(
            self.runtime.dev,
            "g18: stamp slot {} at {:#x}, firmware stamp {:#x}, first value {:#x}\n",
            stamp.slot,
            stamp.address,
            stamp.firmware_address,
            stamp.value
        );
        let retired = self.retire(&mut flight);
        let [flight] = flight;
        dev_info!(
            self.runtime.dev,
            "g18: job 1: {:?}; stamp {:#x}; work {:#x}/{:#x}; head {}; kick {:#x}\n",
            retired.map(|_| ()),
            self.channel
                .compute()?
                .queue
                .stamp()
                .map_or(0, |value| value.stamp()),
            flight.work.firmware,
            flight.work.gpu.ok_or(EINVAL)?,
            flight.head,
            flight.kick
        );
        retired?;
        // The test's own check of what the retired job computed
        if self.output()? != self.channel.compute()?.expected {
            return Err(EPROTO);
        }
        self.staged_output_untouched()
    }

    /// Maps a new output page with the initial words of job `index` of the further jobs in
    /// place of the previous one, while the firmware runs. Returns the previous page.
    fn replace_output(&mut self, index: usize) -> Result<HostPage> {
        let window = &mut self.runtime.window;
        let super::channel::Channel { context, job, .. } = self.channel;
        let service = &self.runtime.service;
        let (window, context) = (
            window.as_mut().ok_or(ENODEV)?,
            context.as_mut().ok_or(ENODEV)?,
        );
        let job = job.as_mut().ok_or(ENODEV)?;
        let initial = &job.further.get(index).ok_or(EINVAL)?[..OUTPUT_WORDS];
        let page = window.alloc_page()?;
        let source = job.staged_output - job.output_offset;
        for at in (0..UAT_PGSZ).step_by(8) {
            window.write(&page, at, &service.image.read64(source + at)?.to_ne_bytes())?;
        }
        for (word, value) in initial.iter().enumerate() {
            window.write(&page, job.output_offset + word * 4, &value.to_ne_bytes())?;
        }
        let previous = job.output;
        let output = window.map_next_live(page, PROT_GPU_RO_FW_SHARED_RW)?;
        // SAFETY: The page belongs to the host window, which outlives the context and is
        // retained with it. The page it replaces stays allocated in the window as well.
        unsafe {
            context.replace_live(job.output_va, window.physical(output)?, !job.skip_gpu_tlbi)
        }?;
        job.output = output;
        Ok(previous)
    }

    /// Runs job `index` of the further jobs: replaces the output page, runs the staged
    /// program and checks that only the new output page received the result.
    pub(super) fn run_next_job(
        &mut self,
        mailboxes: &mut Mailboxes<'bound>,
        index: usize,
    ) -> Result {
        let offset = self.channel.compute()?.output_offset;
        let expected = &self.channel.compute()?.further.get(index).ok_or(EINVAL)?[OUTPUT_WORDS..];
        let expected = [expected[0], expected[1], expected[2], expected[3]];
        let previous_words = self.output()?;
        let previous_output = self.replace_output(index)?;

        let mut flight = [self.start_job(mailboxes, None)?];
        let retired = self.retire(&mut flight);
        let [flight] = flight;
        let (old_now, new_now) = (self.job_words(previous_output, offset)?, self.output()?);
        let verdict = Verdict::of(Observation {
            completed: retired.is_ok() && new_now == expected,
            faulted: self.runtime.is_faulted(),
            entry_consumed: retired.is_ok(),
            old_unchanged: old_now == previous_words,
        });
        let result = match retired {
            Ok(_) if !verdict.passed() => Err(EPROTO),
            other => other.map(|_| ()),
        };
        let stamp = self
            .channel
            .compute()?
            .queue
            .stamp()
            .map_or(0, |value| value.stamp());
        let unreported = retired.is_err() && new_now == expected;
        let text = if verdict == Verdict::NewPageUntouched && unreported {
            "output written to the new page, job not reported by event and stamp"
        } else {
            verdict.text()
        };
        let window = self.runtime.window.as_ref().ok_or(ENODEV)?;
        dev_info!(
            self.runtime.dev,
            "g18: job {} at output {:#x} tlbi={}: {} ({:?}); stamp {:#x}; \
             old page {:x?} -> {:x?}, new page {:x?}, expected {:x?}; \
             pages {:#x}->{:#x}; work {:#x}/{:#x}; head {}; kick {:#x}; commands {}\n",
            flight.timestamp,
            self.channel.compute()?.output_va,
            if self.channel.compute()?.skip_gpu_tlbi {
                "SKIPPED"
            } else {
                "issued"
            },
            text,
            result,
            stamp,
            previous_words,
            old_now,
            new_now,
            expected,
            window.physical(previous_output)?,
            window.physical(self.channel.compute()?.output)?,
            flight.work.firmware,
            flight.work.gpu.ok_or(EINVAL)?,
            flight.head,
            flight.kick,
            if flight.reused { "reused" } else { "new" }
        );
        result?;
        self.channel.compute_mut()?.expected = expected;
        self.staged_output_untouched()
    }

    /// Starts `count` jobs back to back, each with a program and an output of its own, waits
    /// until all are retired and checks what each computed.
    fn run_batch(
        &mut self,
        mailboxes: &mut Mailboxes<'bound>,
        count: u32,
        log: bool,
        tally: &mut Tally,
    ) -> Result {
        let mut flights = KVec::with_capacity(count as usize, GFP_KERNEL)?;
        for _ in 0..count {
            let initial = program::initial(self.channel.compute()?.started + 1);
            flights.push(self.start_job(mailboxes, Some(initial))?, GFP_KERNEL)?;
        }
        let retired = self.retire(&mut flights);
        let mut result = retired.map(|_| ());
        for flight in flights.iter() {
            let instance = flight.instance.as_ref().ok_or(EINVAL)?;
            let (output, expected) = (instance.output(), program::result(instance.initial));
            let intact = instance.guards_intact();
            if retired.is_ok() && (output != expected || !intact) {
                result = Err(EPROTO);
            }
            if log || result.is_err() {
                dev_info!(
                    self.runtime.dev,
                    "g18: queue job {}: value {:#x}; head {}; retired at flag {:?}; \
                     output {:#x} {:x?} -> {:x?}, expected {:x?}, guards {}; \
                     work {:#x}/{:#x} {}; kick {:#x}\n",
                    flight.timestamp,
                    flight.stamp.value,
                    flight.head,
                    flight.reported,
                    instance.output_address(),
                    instance.initial,
                    output,
                    expected,
                    if intact { "intact" } else { "OVERWRITTEN" },
                    flight.work.firmware,
                    flight.work.gpu.ok_or(EINVAL)?,
                    if flight.reused { "reused" } else { "new" },
                    flight.kick
                );
            }
            tally.jobs += 1;
            tally.last = flight.timestamp;
            if flight.reused {
                tally.reused += 1;
            } else {
                tally.new += 1;
            }
            if flight.reported.is_some_and(|flags| flags > 1) {
                tally.later += 1;
            }
        }
        tally.stamp = retired.unwrap_or(tally.stamp);
        result?;
        // No job with an output of its own may write where the staged program writes
        if self.output()? != self.channel.compute()?.expected {
            return Err(EPROTO);
        }
        self.staged_output_untouched()
    }

    /// Runs phase `index` of the device tree's list and logs what the rings hold after it.
    pub(super) fn run_phase(&mut self, mailboxes: &mut Mailboxes<'bound>, index: usize) -> Result {
        let Phase { jobs, depth } = *self.channel.compute()?.phases.get(index).ok_or(EINVAL)?;
        let before = self.runtime.service.events.drained();
        let mut tally = Tally {
            first: self.channel.compute()?.started + 1,
            ..Default::default()
        };
        let mut result = Ok(());
        let mut batch = 0;
        while tally.jobs < jobs && result.is_ok() {
            let count = depth.min(jobs - tally.jobs);
            result = self.run_batch(mailboxes, count, batch < BATCH_LINES, &mut tally);
            batch += 1;
        }
        let drained = self.runtime.service.events.drained();
        dev_info!(
            self.runtime.dev,
            "g18: queue phase {}: {} jobs depth {}: {} ({:?}); jobs {}..{}; stamp {:#x}; \
             flags {} unowned {}; retired after a later flag {}; dm {:?}; queue {:?}; \
             work new {} reused {}; commands live {}\n",
            index,
            jobs,
            depth,
            if result.is_ok() { "PASS" } else { "FAIL" },
            result,
            tally.first,
            tally.last,
            tally.stamp,
            drained.flags - before.flags,
            drained.unowned - before.unowned,
            tally.later,
            self.runtime.service.image.dm_indices()?,
            queue::indices(&self.channel.compute()?.ring),
            tally.new,
            tally.reused,
            self.channel.compute()?.census.count()
        );
        result
    }
}
