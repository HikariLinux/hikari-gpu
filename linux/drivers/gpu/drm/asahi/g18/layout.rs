// SPDX-License-Identifier: MIT

//! Where the buffers of one compute job go, and what each encoded buffer holds.
//!
//! Every buffer has a firmware address in the host window. A buffer the GPU also uses has a
//! second, GPU address in the job's context. The two name the same pages and are never
//! interchangeable.
//!
//! The queue, its hardware queue and the commands of each job are objects of the kernel
//! allocators; the layout only knows their addresses.

use core::ops::Range;

use crate::fw::g18::{
    compute::{
        self,
        ChannelSizes,
        Completion,
        Job,
        Stamp, //
    },
    ksm::{
        self,
        DataMaster,
        Kick,
        QueueConfig, //
    },
    uma,
    EncodeError, //
};

use super::program;

pub(crate) const PAGE: u64 = 1 << 14;

/// GPU addresses at which the memory pool is expected, as the hardware table names them.
const RING_GPU: u64 = 0x100000f0000;
const BLOCK_TABLE_GPU: u64 = 0x7400000000;
const BLOCK_GPU: u64 = 0x7400100000;
const BLOCK_GPU_STRIDE: u64 = 0x300000;

/// One buffer of a job.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Placement {
    /// Address in the firmware window.
    pub(crate) firmware: u64,
    /// Address in the job's GPU context, if the GPU uses the buffer.
    pub(crate) gpu: Option<u64>,
    /// Size in bytes, a multiple of the page size.
    pub(crate) bytes: u64,
}

/// One job of a queue: its number, how the firmware reports it, and where its work command
/// and its command stream are.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Submission {
    /// Number of the job in its queue, from 1.
    pub(crate) timestamp: u64,
    pub(crate) stamp: Stamp,
    pub(crate) work: Placement,
    /// GPU address of the command stream.
    pub(crate) stream: u64,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct JobLayout {
    /// Firmware address of the queue.
    pub(crate) queue: u64,
    pub(crate) hardware_queue: Placement,
    /// The command stream of jobs that run the staged program as it is.
    pub(crate) stream: Placement,
    /// The queue's notifier and list, which are not among the job's buffers.
    pub(crate) completion: Completion,
    pub(crate) channel: Placement,
    pub(crate) preempt: Placement,
    pub(crate) pool: Placement,
    pub(crate) ring: Placement,
    pub(crate) block_table: Placement,
    pub(crate) growth: Placement,
    pub(crate) blocks: [Placement; uma::BLOCKS],
    pub(crate) sizes: ChannelSizes,
}

/// Rounds a nonzero size up to whole pages.
fn pages(bytes: u64) -> Option<u64> {
    bytes
        .checked_next_multiple_of(PAGE)
        .filter(|&bytes| bytes != 0)
}

impl Placement {
    /// Whether the buffer is whole pages, its firmware addresses lie in `firmware`, and its
    /// GPU addresses, if any, do not wrap.
    pub(crate) fn fits(&self, firmware: &Range<u64>) -> bool {
        let end = |start: u64| start.checked_add(self.bytes);
        self.bytes != 0
            && self.bytes % PAGE == 0
            && self.firmware % PAGE == 0
            && self.firmware >= firmware.start
            && end(self.firmware).is_some_and(|end| end <= firmware.end)
            && self
                .gpu
                .is_none_or(|gpu| gpu % PAGE == 0 && end(gpu).is_some())
    }

    /// Whether `bytes` bytes at `offset` lie inside the buffer.
    pub(crate) fn holds(&self, offset: usize, bytes: usize) -> bool {
        offset
            .checked_add(bytes)
            .is_some_and(|end| end as u64 <= self.bytes)
    }
}

/// Hands out consecutive page-aligned addresses of one address range.
struct Cursor {
    next: u64,
    end: u64,
}

impl Cursor {
    fn new(range: &Range<u64>) -> Option<Self> {
        (range.start % PAGE == 0 && range.end % PAGE == 0 && range.start < range.end).then_some(
            Self {
                next: range.start,
                end: range.end,
            },
        )
    }

    /// Takes `bytes` bytes, which must be whole pages.
    fn take(&mut self, bytes: u64) -> Option<u64> {
        let start = self.next;
        let end = start.checked_add(bytes)?;
        if end > self.end {
            return None;
        }
        self.next = end;
        Some(start)
    }
}

impl JobLayout {
    /// Places every buffer of the jobs of `queue`: firmware addresses from `firmware` in the
    /// order of [`Self::buffers()`], GPU addresses of the jobs' own buffers from `gpu`, and
    /// the memory pool at its fixed GPU addresses.
    ///
    /// Returns `None` if a range is not page aligned or too small, or a size overflows.
    pub(crate) fn new(
        firmware: Range<u64>,
        gpu: Range<u64>,
        sizes: ChannelSizes,
        completion: Completion,
        queue: u64,
        hardware_queue: Placement,
    ) -> Option<Self> {
        let (mut firmware, mut gpu) = (Cursor::new(&firmware)?, Cursor::new(&gpu)?);
        let mut host = |bytes: u64| {
            let bytes = pages(bytes)?;
            Some(Placement {
                firmware: firmware.take(bytes)?,
                gpu: None,
                bytes,
            })
        };
        let mut shared = |placement: Placement| {
            Some(Placement {
                gpu: Some(gpu.take(placement.bytes)?),
                ..placement
            })
        };
        let at = |placement: Placement, gpu: u64| Placement {
            gpu: Some(gpu),
            ..placement
        };

        let channel = shared(host(sizes.total)?)?;
        let stream = shared(host(compute::DISPATCH_BYTES as u64)?)?;
        let preempt = shared(host(compute::PREEMPT_BYTES)?)?;
        let pool = host(uma::POOL_BYTES as u64)?;
        let ring = at(
            host(uma::RING_SLOTS * uma::RING_SLOT_BYTES + PAGE)?,
            RING_GPU,
        );
        let block_table = at(host((uma::BLOCKS * 4) as u64)?, BLOCK_TABLE_GPU);
        let growth = host(8)?;
        let mut blocks = [growth; uma::BLOCKS];
        for (index, block) in blocks.iter_mut().enumerate() {
            *block = at(
                host(uma::BLOCK_BYTES)?,
                BLOCK_GPU + index as u64 * BLOCK_GPU_STRIDE,
            );
        }
        Some(Self {
            queue,
            hardware_queue,
            completion,
            channel,
            stream,
            preempt,
            pool,
            ring,
            block_table,
            growth,
            blocks,
            sizes,
        })
    }

    /// Every buffer, in the order of their firmware addresses.
    #[cfg(test)]
    pub(crate) fn buffers(&self) -> [Placement; 7 + uma::BLOCKS] {
        [
            self.channel,
            self.stream,
            self.preempt,
            self.pool,
            self.ring,
            self.block_table,
            self.growth,
            self.blocks[0],
            self.blocks[1],
            self.blocks[2],
        ]
    }

    fn gpu(placement: Placement) -> Result<u64, EncodeError> {
        placement.gpu.ok_or(EncodeError::Address)
    }

    /// The slot of the memory pool, which the low 16 bits of a job's pool selection name.
    pub(crate) fn pool_slot() -> u64 {
        program::STATE.uma_config & 0xffff
    }

    /// The job as its work command describes it, running the staged program in GPU context
    /// `context`.
    pub(crate) fn job(&self, context: u32, submission: &Submission) -> Result<Job, EncodeError> {
        self.job_with(
            context,
            submission,
            compute::DISPATCH_BYTES as u64,
            program::STATE,
        )
    }

    /// As [`Self::job()`], for a command stream of `stream_bytes` bytes whose program needs
    /// the register values `state`.
    pub(crate) fn job_with(
        &self,
        context: u32,
        submission: &Submission,
        stream_bytes: u64,
        state: compute::ProgramState,
    ) -> Result<Job, EncodeError> {
        Ok(Job {
            context,
            timestamp: submission.timestamp,
            work: Self::gpu(submission.work)?,
            notifier: self.completion.notifier,
            stamp: submission.stamp,
            pool: self.pool.firmware,
            preempt: Self::gpu(self.preempt)?,
            stream: submission.stream,
            stream_bytes,
            channel: Self::gpu(self.channel)?,
            sizes: self.sizes,
            state,
        })
    }

    pub(crate) fn queue_config(&self) -> Result<QueueConfig, EncodeError> {
        Ok(QueueConfig {
            gpu_address: Self::gpu(self.hardware_queue)?,
            firmware_address: self.hardware_queue.firmware,
            id: program::HARDWARE_QUEUE,
            priority: program::PRIORITY,
            data_master: DataMaster::Compute,
        })
    }

    /// Encodes the command that tells the firmware to start the job's hardware queue entry.
    pub(crate) fn encode_kick(
        &self,
        output: &mut [u8; ksm::KICK_BYTES],
        timestamp: u64,
    ) -> Result<(), EncodeError> {
        ksm::encode_kicks(output, &self.queue_config()?, 1, timestamp)
    }

    /// Encodes the command that tells the firmware about the hardware queue.
    pub(crate) fn encode_config(
        &self,
        output: &mut [u8; ksm::CONFIG_BYTES],
    ) -> Result<(), EncodeError> {
        ksm::encode_config(output, &self.queue_config()?)
    }

    /// Encodes the hardware queue entry of a job and returns its offset in the queue.
    pub(crate) fn encode_hardware_entry(
        &self,
        output: &mut [u8; ksm::ENTRY_BYTES],
        context: u32,
        submission: &Submission,
    ) -> Result<usize, EncodeError> {
        let phases = self.job(context, submission)?.phase_references();
        let kick = Kick {
            priority: program::PRIORITY,
            timestamp: submission.timestamp,
            work: submission.work.firmware,
            queue: self.queue,
            qos: program::QOS,
            uma_bank: uma::EVENT_BANK,
            uma_channel: context,
            phases: &phases,
        };
        ksm::encode_entry(output, &kick)?;
        Ok(ksm::entry_offset(submission.timestamp))
    }

    pub(crate) fn encode_pool(
        &self,
        output: &mut [u8; uma::POOL_BYTES],
    ) -> Result<(), EncodeError> {
        let pool = uma::Pool {
            slot: Self::pool_slot() as u32,
            ring: Self::gpu(self.ring)? + uma::RING_SLOT_OFFSET,
            block_table: Self::gpu(self.block_table)?,
            growth: self.growth.firmware,
        };
        uma::encode_pool(output, &pool)
    }

    pub(crate) fn encode_block_table(
        &self,
        output: &mut [u8; uma::BLOCKS * 4],
    ) -> Result<(), EncodeError> {
        let mut blocks = [0; uma::BLOCKS];
        for (address, block) in blocks.iter_mut().zip(self.blocks) {
            *address = Self::gpu(block)?;
        }
        uma::encode_block_table(output, &blocks)
    }

    /// Encodes the command stream that dispatches the program whose load sequence is at GPU
    /// address `pipeline`.
    pub(crate) fn encode_stream(
        output: &mut [u8; compute::DISPATCH_BYTES],
        pipeline: u64,
    ) -> Result<(), EncodeError> {
        compute::encode_direct_dispatch(output, pipeline, program::PIPELINE_FLAGS, [1; 3], [1; 3])
    }
}
