// SPDX-License-Identifier: MIT

//! One compute job: its work command, register phases, command stream and completion records.

use super::{
    put,
    rce::{
        self,
        RegisterWrite, //
    },
    EncodeError, //
};

pub(crate) const WORK_BYTES: usize = 4128;
pub(crate) const DISPATCH_BYTES: usize = 52;

/// Firmware addresses of a queue's completion objects.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Completion {
    /// The notifier, which the work commands of the queue name.
    pub(crate) notifier: u64,
    /// The list the firmware links waiting notifiers into, which the queue names.
    pub(crate) list: u64,
}

/// Where the firmware reports that a job finished, and with which value.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Stamp {
    /// Firmware address of the stamp that the host reads.
    pub(crate) address: u64,
    /// Firmware address of the stamp that the firmware keeps for itself.
    pub(crate) firmware_address: u64,
    /// Number by which events name the stamp.
    pub(crate) slot: u32,
    /// Value the stamp holds once the job finished.
    pub(crate) value: u32,
}

/// Bytes the GPU may use to save a preempted job, and the four state words after them.
pub(crate) const PREEMPT_RESERVE: u64 = 0x100000;
pub(crate) const PREEMPT_BYTES: u64 = PREEMPT_RESERVE + 32;

const TAG_WORK: u32 = 3;
const PHASES: usize = 64;
const PHASE0_WRITES: usize = 38;
const PHASE1_WRITES: usize = 4;
/// Writes of the first phase that the hardware replays itself.
const PHASE0_HARDWARE_WRITES: usize = 36;

const CDM_CONFIG: u64 = 0x154024231;
const CDM_CONFIG_RUN: u64 = 8;
const CDM_FENCE: u32 = 0x60000160;
const CDM_TERMINATE: u32 = 0x40000000;
const DIRECT_DISPATCH: u32 = 0x40000001;
const RCE_107A0: u64 = 0x00ff0000;
const CODE_WINDOWS: [u64; 2] = [0x7000000000, 0x7100000000];

/// Sizes of the memory that holds the state of every shader core between jobs.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct ChannelSizes {
    pub(crate) span: u64,
    pub(crate) bank: u64,
    pub(crate) total: u64,
}

impl ChannelSizes {
    /// Derives the sizes from the core configuration word of the GPU.
    pub(crate) fn from_core_config(config: u32) -> Option<Self> {
        let groups = u64::from((config >> 16) & 15) * u64::from((config >> 8) & 255);
        let cores = u64::from(config & 255);
        let span = (groups * 10 + cores).checked_sub(10)? * 6144;
        if groups == 0 || span == 0 {
            return None;
        }
        let bank = (span + groups * 64 + 1023) & !1023;
        Some(Self {
            span,
            bank,
            total: 2 * bank + groups * 2048 + 1024,
        })
    }
}

/// Register values that the platform's driver derives from the program and its own state.
#[derive(Debug, Copy, Clone)]
pub(crate) struct ProgramState {
    pub(crate) rce_a5e0: u64,
    pub(crate) rce_101d8: u64,
    pub(crate) rce_1a0d8: u64,
    pub(crate) channel_mode: u64,
    /// Selects the memory pool; its low 16 bits are the pool's slot.
    pub(crate) uma_config: u64,
    pub(crate) pool_flag: u8,
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct Job {
    /// GPU context the job runs in.
    pub(crate) context: u32,
    pub(crate) timestamp: u64,
    /// GPU address of the work command itself.
    pub(crate) work: u64,
    /// Firmware addresses.
    pub(crate) notifier: u64,
    pub(crate) stamp: Stamp,
    pub(crate) pool: u64,
    /// GPU addresses.
    pub(crate) preempt: u64,
    pub(crate) stream: u64,
    pub(crate) stream_bytes: u64,
    pub(crate) channel: u64,
    pub(crate) sizes: ChannelSizes,
    pub(crate) state: ProgramState,
}

fn write(register: u32, value: u64, mode: u8) -> RegisterWrite {
    RegisterWrite {
        register,
        value,
        mode,
    }
}

impl Job {
    /// The four writes that point the hardware at the two banks of channel state. Each phase
    /// uses the banks the other way round.
    fn bank_writes(&self, phase: usize) -> [RegisterWrite; PHASE1_WRITES] {
        let (span, bank) = (self.sizes.span, self.sizes.bank);
        let (first, second) = if phase == 0 {
            (self.channel + bank, self.channel)
        } else {
            (self.channel, self.channel + bank)
        };
        [
            write(0x10098, first | 5, 1),
            write(0x10090, first + span, 1),
            write(0xa5c0, second | 5, 1),
            write(0xa5c8, second + span, 1),
        ]
    }

    fn phase0(&self) -> [RegisterWrite; PHASE0_WRITES] {
        let state_words = self.preempt + PREEMPT_RESERVE;
        let context = u64::from(self.context) << 8;
        let banks = self.bank_writes(0);
        [
            write(0x1a510, self.preempt, 0),
            write(0x1a420, self.stream, 0),
            write(0x1a4d0, state_words, 0),
            write(0x1a4d8, state_words + 8, 0),
            write(0x1a4e0, state_words + 16, 0),
            write(0x1a4e8, state_words + 24, 0),
            write(0x1a440, CDM_CONFIG, 0),
            write(0xa5e0, self.state.rce_a5e0, 1),
            write(0x1a458, 0x10c08860, 0),
            write(0x101d8, self.state.rce_101d8, 1),
            write(0xa110, 0xffff00000000, 1),
            write(0xa130, CODE_WINDOWS[0], 1),
            write(0xa150, CODE_WINDOWS[1], 1),
            write(0x1a078, 0, 1),
            write(0x1a080, 0, 1),
            write(0x1a048, 0, 1),
            write(0x1a050, 0, 1),
            write(0x1a0a8, 0, 1),
            write(0x1a0b0, 0, 1),
            write(0x101d0, 0, 1),
            write(0x1a0d8, self.state.rce_1a0d8, 1),
            write(0x1a108, 1, 1),
            write(0x107a0, RCE_107A0, 1),
            write(0x1a540, 1, 0),
            write(0x11208, 1, 1),
            write(0xa350, 1, 1),
            write(0xa730, self.state.channel_mode, 1),
            write(0x10200, context, 1),
            write(0x10428, context, 0),
            write(0x10240, self.state.uma_config, 1),
            write(0xa610, 0, 1),
            write(0x10228, (self.channel + 2 * self.sizes.bank) | 1 << 60, 1),
            banks[0],
            banks[1],
            banks[2],
            banks[3],
            write(0xa730, 0, 1),
            write(0x1a440, CDM_CONFIG | CDM_CONFIG_RUN, 0),
        ]
    }

    fn phase_address(&self, phase: usize) -> u64 {
        self.work + (PHASES + phase * rce::PHASE_BYTES) as u64
    }

    /// GPU address and length of each register phase, for the hardware queue entry.
    pub(crate) fn phase_references(&self) -> [(u64, u8); 2] {
        [
            (self.phase_address(0), PHASE0_HARDWARE_WRITES as u8),
            (self.phase_address(1), PHASE1_WRITES as u8),
        ]
    }

    /// Encodes the work command into `output`, which must be [`WORK_BYTES`] long.
    ///
    /// Kept out of line: its register list would otherwise sit in the caller's frame while the
    /// caller allocates and maps pages.
    #[inline(never)]
    pub(crate) fn encode_work(&self, output: &mut [u8]) -> Result<(), EncodeError> {
        if output.len() != WORK_BYTES {
            return Err(EncodeError::Size);
        }
        if self.context >= 64 {
            return Err(EncodeError::Index);
        }
        output.fill(0);
        put(output, 0, TAG_WORK.to_le_bytes());
        put(output, 12, self.context.to_le_bytes());
        put(output, 16, self.notifier.to_le_bytes());
        put(output, 24, (PHASE0_HARDWARE_WRITES as u16).to_le_bytes());
        put(output, 26, (PHASE0_WRITES as u16).to_le_bytes());
        put(output, 28, (PHASE0_WRITES as u16).to_le_bytes());

        let (first, second) =
            output[PHASES..PHASES + 2 * rce::PHASE_BYTES].split_at_mut(rce::PHASE_BYTES);
        let first = first.try_into().map_err(|_| EncodeError::Size)?;
        rce::encode_phase(first, self.phase_address(0), &self.phase0())?;
        let second = second.try_into().map_err(|_| EncodeError::Size)?;
        rce::encode_phase(second, self.phase_address(1), &self.bank_writes(1))?;

        put(output, 3800, self.preempt.to_le_bytes());
        put(
            output,
            3808,
            (self.stream + self.stream_bytes).to_le_bytes(),
        );
        put(output, 3848, CDM_CONFIG.to_le_bytes());
        put(output, 3904, self.stamp.address.to_le_bytes());
        put(output, 3912, self.stamp.firmware_address.to_le_bytes());
        put(output, 3920, self.stamp.value.to_le_bytes());
        put(output, 3924, self.stamp.slot.to_le_bytes());
        put(output, 3936, self.timestamp.to_le_bytes());
        put(output, 3944, 1u64.to_le_bytes());
        put(output, 4012, self.pool.to_le_bytes());
        output[4020] = self.state.pool_flag;
        put(output, 4102, RCE_107A0.to_le_bytes());
        Ok(())
    }
}

/// Encodes a command stream that dispatches the program whose shader load sequence is at GPU
/// address `pipeline`, once per thread of `grid`, and then ends the job.
pub(crate) fn encode_direct_dispatch(
    output: &mut [u8; DISPATCH_BYTES],
    pipeline: u64,
    pipeline_flags: u32,
    grid: [u32; 3],
    threads: [u32; 3],
) -> Result<(), EncodeError> {
    if pipeline >> 48 != 0 {
        return Err(EncodeError::Address);
    }
    if pipeline & 63 != 0 {
        return Err(EncodeError::Alignment);
    }
    if pipeline_flags >> 22 != 0 || grid.contains(&0) || threads.contains(&0) {
        return Err(EncodeError::Size);
    }
    let words = [
        0,
        ((pipeline >> 16) as u32 & 0xffc00000) | pipeline_flags,
        (pipeline >> 6) as u32,
        DIRECT_DISPATCH,
        grid[0],
        grid[1],
        grid[2],
        threads[0],
        threads[1],
        threads[2],
        CDM_FENCE,
        CDM_TERMINATE,
        0,
    ];
    for (index, word) in words.into_iter().enumerate() {
        put(output, index * 4, word.to_le_bytes());
    }
    Ok(())
}
