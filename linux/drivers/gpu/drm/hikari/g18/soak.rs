// SPDX-License-Identifier: MIT

//! Explicit post-probe compute tests through the registered submission service.

use kernel::{
    debugfs,
    prelude::*,
    sync::Arc,
    time::{delay::fsleep, Delta, Instant, Monotonic},
};

use crate::workqueue::WorkError;

use super::{
    flight::Program,
    program,
    role::{EP_PEER, MSG_DM_DOORBELL},
    service::Service,
};

const MAX_DEPTH: u32 = 3;
const SETTLE_TIMEOUT: Delta = Delta::from_secs(2);

#[derive(Default)]
pub(super) struct State {
    jobs: u32,
    depth: u32,
    completed: u32,
    batches: u32,
    first: u64,
    last: u64,
    reused: u32,
    running: bool,
    error: Option<Error>,
}

struct Request(Arc<Service>);

pub(crate) struct Control {
    _file: Option<Pin<KBox<debugfs::File<Request>>>>,
    _dvfs: Option<Pin<KBox<debugfs::File<Request>>>>,
}

impl Control {
    pub(super) fn new(service: Arc<Service>, enable_compute_test: bool) -> Result<Self> {
        let directory = debugfs::Dir::new(c"hikari-g18");
        let file = if enable_compute_test {
            Some(KBox::pin_init(
                directory.read_write_callback_file(
                    c"compute_test",
                    Request(Arc::clone(&service)),
                    &|request, out| {
                        let state = request.0.test.lock();
                        writeln!(
                            out,
                            "running={} completed={} jobs={} depth={} batches={} first={} last={} reused={} error={:?}",
                            state.running, state.completed, state.jobs, state.depth, state.batches,
                            state.first, state.last, state.reused, state.error
                        )?;
                        let channel = request.0.channel.lock();
                        let drained = request.0.events.drained();
                        let (doorbells, recoveries) = request.0.counters();
                        let indices = channel.rings()[0].ok_or(core::fmt::Error)?;
                        writeln!(
                            out,
                            "started={} finished={} pending={} announced={} live={} dm={:?} queue={:?} doorbells={} recoveries={} events={} flags={} unowned={} telemetry={}",
                            channel.started(), request.0.events.notifier().finished(), channel.pending,
                            channel.announced, channel.live(), request.0.image.dm_indices(),
                            indices, doorbells, recoveries,
                            drained.events, drained.flags, drained.unowned, drained.telemetry
                        )
                    },
                    &|request, input| {
                        let length = input.len();
                        if length > 64 {
                            return Err(E2BIG);
                        }
                        let mut bytes = [0; 64];
                        input.read_slice(&mut bytes[..length])?;
                        let text = core::str::from_utf8(&bytes[..length]).map_err(|_| EINVAL)?;
                        let mut words = text.split_ascii_whitespace();
                        let jobs = words.next().ok_or(EINVAL)?.parse::<u32>().map_err(|_| EINVAL)?;
                        let depth = words.next().ok_or(EINVAL)?.parse::<u32>().map_err(|_| EINVAL)?;
                        if words.next().is_some() {
                            return Err(EINVAL);
                        }
                        request.0.request_test(jobs, depth)
                    },
                ),
                GFP_KERNEL,
            )?)
        } else {
            None
        };
        let dvfs = if service.dvfs.is_some() {
            Some(KBox::pin_init(
                directory.read_write_callback_file(
                    c"dvfs",
                    Request(service),
                    &|request, out| {
                        let dvfs = request.0.dvfs.as_ref().ok_or(core::fmt::Error)?;
                        let t = dvfs
                            .telemetry(&request.0.image)
                            .map_err(|_| core::fmt::Error)?;
                        let temp_sign = if t.temp_tenths_c < 0 { "-" } else { "" };
                        let temp_abs = t.temp_tenths_c.unsigned_abs();
                        writeln!(
                            out,
                            "pstate={}/{} cap={} freq_mhz={} target_mhz={}.{} min_mhz={} max_mhz={} power_mw={} max_power_mw={} temp_c={}{}.{} demanded={} pi_demanded={} ceiling={} reason={} effective={}",
                            t.current_pstate,
                            t.max_pstate,
                            t.cap_pstate,
                            t.measured_freq_mhz,
                            t.target_freq_tenths_mhz / 10,
                            t.target_freq_tenths_mhz % 10,
                            t.min_freq_mhz,
                            t.max_freq_mhz,
                            t.power_mw,
                            t.max_power_mw,
                            temp_sign,
                            temp_abs / 10,
                            temp_abs % 10,
                            t.demanded_scaled,
                            t.pi_demanded_scaled,
                            t.ceiling_scaled,
                            t.ceiling_reason,
                            t.effective_scaled,
                        )
                    },
                    &|request, input| {
                        let dvfs = request.0.dvfs.as_ref().ok_or(ENODEV)?;
                        let length = input.len();
                        if length > 32 {
                            return Err(E2BIG);
                        }
                        let mut bytes = [0; 32];
                        input.read_slice(&mut bytes[..length])?;
                        let text = core::str::from_utf8(&bytes[..length])
                            .map_err(|_| EINVAL)?
                            .trim();
                        let pstate = if text == "max" || text == "auto" {
                            dvfs.max_pstate()
                        } else if text == "min" {
                            1
                        } else {
                            text.parse::<u32>().map_err(|_| EINVAL)?
                        };
                        dvfs.set_cap_pstate(&request.0.image, pstate)?;
                        Ok(())
                    },
                ),
                GFP_KERNEL,
            )?)
        } else {
            None
        };
        Ok(Self {
            _file: file,
            _dvfs: dvfs,
        })
    }
}

struct Batch {
    first: u64,
    last: u64,
    reused: u32,
}

impl Service {
    fn request_test(&self, jobs: u32, depth: u32) -> Result {
        if jobs == 0 || !(1..=MAX_DEPTH).contains(&depth) {
            return Err(EINVAL);
        }
        let mut state = self.test.lock();
        let channel = self.channel.lock();
        if !self.is_accepting() {
            return Err(ENODEV);
        }
        if state.running || !channel.is_idle() {
            return Err(EBUSY);
        }
        if channel
            .compute()?
            .started
            .checked_add(jobs.into())
            .ok_or(EOVERFLOW)?
            >= 1 << 23
        {
            return Err(EOVERFLOW);
        }
        *state = State {
            jobs,
            depth,
            first: channel.compute()?.started + 1,
            last: channel.compute()?.started,
            running: true,
            ..State::default()
        };
        pr_info!(
            "g18: service test requested: jobs {}, depth {}, first {}\n",
            jobs,
            depth,
            state.first
        );
        Ok(())
    }

    fn run_batch(&self, count: u32, log: bool) -> Result<Batch> {
        let mut flights = KVec::with_capacity(count as usize, GFP_KERNEL)?;
        let result = (|| {
            self.link.with_bound(|dev, live| {
                let mut channel = self.channel.lock();
                if !self.is_accepting() {
                    return Err(ENODEV);
                }
                if !channel.is_idle() {
                    return Err(EBUSY);
                }
                for _ in 0..count {
                    let initial = program::initial(channel.compute()?.started + 1);
                    let (flight, publication) =
                        channel.publish_job(dev, self, Program::Own(initial))?;
                    flights.push(flight, GFP_KERNEL)?;
                    let queue = channel.compute()?.layout.queue;
                    channel.publish_dm(self, queue, publication)?;
                    live.send(EP_PEER, MSG_DM_DOORBELL)?;
                }
                Ok(())
            })?;

            flights.last().ok_or(EINVAL)?.wait()?;
            self.link.with_bound(|dev, _| {
                if self.is_faulted() {
                    return Err(EIO);
                }
                self.channel.lock().retire(dev, self, &mut flights)?;
                Ok(())
            })?;
            let mut reused = 0;
            for flight in &flights {
                let instance = flight.instance.as_ref().ok_or(EINVAL)?;
                let output = instance.output();
                let expected = program::result(instance.initial);
                let intact = instance.guards_intact();
                if log || output != expected || !intact {
                    pr_info!("g18: service job {}: value {:#x}; head {}; flags {:?}; output {:#x} {:x?} -> {:x?}, expected {:x?}, guards {}; work {:#x}; reused {}\n",
                        flight.timestamp, flight.stamp.value, flight.head, flight.reported,
                        instance.output_address(), instance.initial, output, expected,
                        if intact { "intact" } else { "OVERWRITTEN" }, flight.work.firmware, flight.reused);
                }
                if output != expected || !intact {
                    self.fault(WorkError::Unknown);
                    return Err(EPROTO);
                }
                reused += u32::from(flight.reused);
            }
            let start = Instant::<Monotonic>::now();
            loop {
                let settled = self
                    .link
                    .with_bound(|_, _| self.channel.lock().settle(self))?;
                if settled {
                    break;
                }
                if self.is_faulted() {
                    return Err(EIO);
                }
                if start.elapsed() >= SETTLE_TIMEOUT {
                    return Err(ETIMEDOUT);
                }
                fsleep(Delta::from_millis(1));
            }
            Ok(Batch {
                first: flights.first().ok_or(EINVAL)?.timestamp,
                last: flights.last().ok_or(EINVAL)?.timestamp,
                reused,
            })
        })();
        if let Err(error) = result {
            if !self.channel.lock().is_idle() {
                self.fault(if error == ETIMEDOUT {
                    WorkError::Timeout
                } else {
                    WorkError::Unknown
                });
            }
        }
        result
    }

    pub(super) fn run_test(&self) {
        let (count, log) = {
            let state = self.test.lock();
            if !state.running {
                return;
            }
            let remaining = state.jobs - state.completed;
            (
                remaining.min(state.depth),
                state.batches < 4 || remaining <= state.depth,
            )
        };
        let result = self.run_batch(count, log);
        let mut state = self.test.lock();
        match result {
            Ok(batch) => {
                if batch.first != state.last + 1 || batch.last - batch.first + 1 != u64::from(count)
                {
                    self.fault(WorkError::Unknown);
                    state.error = Some(EPROTO);
                    state.running = false;
                    return;
                }
                state.completed += count;
                state.batches += 1;
                state.last = batch.last;
                state.reused += batch.reused;
                if state.completed == state.jobs {
                    state.running = false;
                    pr_info!("g18: service test PASS: jobs {}, depth {}, batches {}, timestamps {}..{}, reused {}\n",
                        state.completed, state.depth, state.batches, state.first, state.last, state.reused);
                }
            }
            Err(error) => {
                state.running = false;
                state.error = Some(error);
                pr_err!(
                    "g18: service test stopped: completed {}/{}, error {:?}\n",
                    state.completed,
                    state.jobs,
                    error
                );
            }
        }
    }

    pub(super) fn cancel_test(&self, error: Error) {
        let mut state = self.test.lock();
        if state.running {
            state.running = false;
            state.error = Some(error);
            pr_info!(
                "g18: service test canceled: completed {}/{}\n",
                state.completed,
                state.jobs
            );
        }
    }
}
