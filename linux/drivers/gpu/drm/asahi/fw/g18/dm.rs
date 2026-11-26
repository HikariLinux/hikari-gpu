// SPDX-License-Identifier: MIT

//! Firmware work queues and the entries that publish their work to a data master.

use super::{
    ksm::DataMaster,
    put, //
};

/// Bytes at the start of a queue page that [`encode_barrier_queue`] lays out. The rest is zero.
pub(crate) const QUEUE_BYTES: usize = 0x200;
/// Bytes at the start of a queue page that [`encode_job_queue`] lays out: everything up to
/// the end of the ring. The rest is zero.
pub(crate) const JOB_QUEUE_BYTES: usize = COMMAND;
pub(crate) const ENTRY_BYTES: usize = 24;

const STATE: usize = 0x80;
const RING: usize = 0x100;
const COMMAND: usize = 0x140;
const STAMP: usize = 0x190;

/// Offset in a queue page of the address of the list of jobs the queue belongs to.
const QUEUE_JOBS: usize = 0x10;

/// Offset in a queue page of the count of ring entries the firmware fetched.
pub(crate) const QUEUE_FETCHED: usize = 0x1c;
/// Offset in a queue page of the count of ring entries the firmware completed.
pub(crate) const QUEUE_DONE: usize = STATE;
/// Offset in a queue page of the count of ring entries the firmware saw published.
pub(crate) const QUEUE_SEEN: usize = STATE + 0x30;
/// Offset in a queue page of the count of ring entries the host published.
pub(crate) const QUEUE_WRITE: usize = STATE + 0x40;

/// Number of entries of a queue's ring.
pub(crate) const RING_CAPACITY: u32 = 8;
/// Number of entries of a data master's ring. Its indices wrap.
pub(crate) const RING_ENTRIES: u32 = 256;
const TAG_BARRIER: u32 = 4;
const STAMP_VALUE: u32 = 0x100;

/// Lays out the queue description and its state, with an empty ring.
fn encode_header(output: &mut [u8], va: u64) {
    let at = |offset: usize| (va + offset as u64).to_le_bytes();
    output.fill(0);
    put(output, 0, at(STATE));
    put(output, 8, at(RING));
    put(output, 0x24, (-1i32).to_le_bytes());
    put(output, 0x28, 4u32.to_le_bytes());
    put(output, 0x40, (-1i32).to_le_bytes());
    put(output, 0x44, 1u32.to_le_bytes());
    put(output, STATE + 0x50, (-1i32).to_le_bytes());
    put(output, STATE + 0x60, RING_CAPACITY.to_le_bytes());
}

/// Lays out the queue description, its state and a ring whose first entry is published and
/// names the command at [`COMMAND`].
fn encode_queue(output: &mut [u8], va: u64) {
    let at = |offset: usize| (va + offset as u64).to_le_bytes();
    encode_header(output, va);
    put(output, QUEUE_WRITE, 1u32.to_le_bytes());
    put(output, RING, at(COMMAND));
}

/// Lays out the queue that a job queue starts from, at firmware address `va`: no ring entry
/// yet, and `jobs` as the list its notifier waits in.
pub(crate) fn encode_job_queue(output: &mut [u8; JOB_QUEUE_BYTES], va: u64, jobs: u64) {
    encode_header(output, va);
    put(output, QUEUE_JOBS, jobs.to_le_bytes());
}

/// Offset in a queue page of ring entry `index`, which holds the address of a command.
pub(crate) const fn ring_entry(index: u32) -> usize {
    RING + index as usize * 8
}

/// The data master ring index that follows `index`.
pub(crate) fn next_entry(index: u32) -> u32 {
    (index + 1) % RING_ENTRIES
}

/// Lays out a queue at firmware address `va` whose ring holds one published barrier. The barrier
/// waits for a stamp in the same page that already holds the awaited value.
pub(crate) fn encode_barrier_queue(output: &mut [u8; QUEUE_BYTES], va: u64) {
    let at = |offset: usize| (va + offset as u64).to_le_bytes();
    encode_queue(output, va);
    put(output, COMMAND, TAG_BARRIER.to_le_bytes());
    put(output, COMMAND + 4, at(STAMP));
    put(output, COMMAND + 24, STAMP_VALUE.to_le_bytes());
    put(output, COMMAND + 52, 1u32.to_le_bytes());
    put(output, STAMP, STAMP_VALUE.to_le_bytes());
}

/// Encodes the data master ring entry that publishes the ring entries below `head` of the queue
/// at firmware address `queue`. `new` marks the first entry that names this queue.
pub(crate) fn encode_entry(
    output: &mut [u8; ENTRY_BYTES],
    queue: u64,
    data_master: DataMaster,
    head: u16,
    new: bool,
) {
    encode_entry_with_channel(output, queue, data_master, head, 0, new);
}

pub(crate) fn encode_entry_with_channel(
    output: &mut [u8; ENTRY_BYTES],
    queue: u64,
    data_master: DataMaster,
    head: u16,
    channel: u8,
    new: bool,
) {
    output.fill(0);
    put(output, 8, queue.to_le_bytes());
    put(output, 16, (data_master as u32).to_le_bytes());
    put(output, 20, head.to_le_bytes());
    output[22] = channel;
    output[23] = new.into();
}
