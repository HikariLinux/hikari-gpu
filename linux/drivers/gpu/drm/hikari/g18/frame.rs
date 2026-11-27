// SPDX-License-Identifier: MIT

//! Work commands of the first frame of the 64x64 single-sample profile.
//!
//! Register values that are neither an owned address, a caller input nor a user address are
//! constants of this profile. The frame is refused for any other render target.

use super::render_layout::RenderLayout;
use crate::fw::g18::{
    fragment,
    rce::RegisterWrite,
    render::Geometry,
    ta,
    target::{self, Carve, Target},
    EncodeError,
};

pub(crate) const TA_WRITES: usize = 91;
pub(crate) const FRAGMENT_WRITES: [usize; fragment::PHASES] = [92, 17, 24, 12];
/// Writes the hardware replays itself, which end before the register overrides.
pub(crate) const HARDWARE_WRITES: u16 = 88;
const FRAGMENT_FIELD_130: u16 = 90;

pub(crate) const TARGET: Target = Target {
    width: 64,
    height: 64,
    layers: 1,
    tile_width: 32,
    tile_height: 32,
    field_76: 8,
    field_80: 8,
    cores: 2,
    third_segment: true,
};

pub(crate) const MAX_TARGET: Target = Target {
    width: crate::fw::g18::render::MAX_DIMENSION,
    height: crate::fw::g18::render::MAX_DIMENSION,
    ..TARGET
};

const TILE_CONTROL: u64 = 0x0010_06a0_0003_6011;
const TIMESTAMP_FLAGS: u64 = 0x100 << 32;
const TA_FIELD_2142: u64 = 0x700;
const METRICS_BIAS: u64 = 0x70_0000_0000;
const METRICS_HIGH: u64 = 1 << 42;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Stamp {
    pub(crate) address: u64,
    pub(crate) firmware_address: u64,
    pub(crate) value: u32,
    pub(crate) slot: u32,
}

/// One job, as the kernel allocators and the queue describe it.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Job {
    /// GPU address of the work command.
    pub(crate) work: u64,
    pub(crate) sequence: u64,
    /// Firmware address of the queue's notifier.
    pub(crate) notifier: u64,
    pub(crate) stamp: Stamp,
    pub(crate) queue: u32,
    pub(crate) timestamp: u32,
    /// Value of the three registers that identify the job.
    pub(crate) token: u64,
}

/// Runtime identities and profile values supplied by the caller.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Input {
    pub(crate) context: u32,
    pub(crate) context_generation: u64,
    pub(crate) ta: Job,
    pub(crate) fragment: Job,
    /// Firmware addresses of the two cells the firmware reports host times in.
    pub(crate) time_cells: [u64; 2],
    /// Index of the parameter buffer's entry in the hardware table.
    pub(crate) parameter_id: u32,
    pub(crate) pool_slot: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) rasterization_disabled: bool,
}

impl Input {
    fn context_cookie(&self) -> u64 {
        u64::from(self.context) << 58 | self.context_generation
    }
}

/// Optional depth/stencil (ZLS) state for a render pass.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Zls {
    pub(crate) zls_ctrl: u64,
    pub(crate) isp_zls_pixels: u32,
    pub(crate) isp_bgobjdepth: u32,
    pub(crate) isp_bgobjvals: u32,
    pub(crate) depth_base: u64,
    pub(crate) depth_comp_base: u64,
    pub(crate) stencil_base: u64,
    pub(crate) stencil_comp_base: u64,
}

impl Zls {
    pub(crate) const DEFAULT: Self = Self {
        zls_ctrl: 0,
        isp_zls_pixels: 0,
        isp_bgobjdepth: 0x3f80_0000,
        isp_bgobjvals: 0x300,
        depth_base: 0,
        depth_comp_base: 0,
        stencil_base: 0,
        stencil_comp_base: 0,
    };
}

/// GPU addresses of the user's command data, which the layout does not own.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct User {
    /// Vertex registers 0x10110 and 0x1c9b0.
    pub(crate) ta_10110: u64,
    /// Vertex registers 0x10118 and 0x1c9b8.
    pub(crate) ta_10118: u64,
    pub(crate) ta_1c950: u64,
    /// First and last value of vertex register 0x1c880.
    pub(crate) ta_1c880: [u64; 2],
    /// Fragment registers 0x15380 and 0x153b8.
    pub(crate) fragment_15380: u64,
    /// Fragment register 0x15370 in the first phase and in the later phases.
    pub(crate) fragment_15370: [u64; 2],
    /// Fragment registers 0x16460 and 0x16090.
    pub(crate) fragment_16460: u64,
    pub(crate) fragment_7456: u64,
    pub(crate) fragment_7472: u64,
    /// Optional depth/stencil ZLS registers.
    pub(crate) zls: Zls,
    /// G18 fragment varying/coefficient SRAM mode bitmask:
    /// bit 0: 0x10050=0x100000 & 0xa5f0=0xa002a; bit 1: 0x10790 low16=0x0010 (vs 0x03ef).
    pub(crate) fragment_varyings_mode: u8,
}

/// Addresses of the objects the frame references and the caller owns.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Owned {
    /// Firmware address of the pool's 160-byte state.
    pub(crate) pool: u64,
    /// Firmware addresses of the parameter buffer's state, the scene's record and the end of
    /// the records.
    pub(crate) parameter_state: u64,
    pub(crate) record: u64,
    pub(crate) records_end: u64,
    /// Full GPU address of the scene's metrics.
    pub(crate) metrics: u64,
    /// Heap-relative GPU address of the scene.
    pub(crate) scene: u64,
    /// Heap-relative and full GPU address of the target ring.
    pub(crate) ring_heap: u64,
    pub(crate) ring: u64,
    /// Heap-relative and full GPU address of the first segment of the target buffer.
    pub(crate) buffer_heap: u64,
    pub(crate) buffer: u64,
    pub(crate) buffer_bytes: u64,
    pub(crate) target: target::Layout,
}

impl Owned {
    /// The objects of `layout`, with the scene in parameter record `slot` for `width` x `height`.
    pub(crate) fn for_target<const N: usize>(
        layout: &RenderLayout<N>,
        slot: u32,
        width: u32,
        height: u32,
    ) -> Result<Self, EncodeError> {
        Self::for_client(
            layout,
            &layout.parameters,
            layout.ring_gpu(),
            layout.buffer_gpu(),
            slot,
            width,
            height,
        )
    }

    /// Like [`Self::for_target()`], using per-client isolated [`Parameters`], ring, and target buffer.
    pub(crate) fn for_client<const N: usize>(
        layout: &RenderLayout<N>,
        parameters: &super::parameters::Parameters<N>,
        ring_gpu: u64,
        buffer_gpu: u64,
        slot: u32,
        width: u32,
        height: u32,
    ) -> Result<Self, EncodeError> {
        let target = Target {
            width,
            height,
            ..TARGET
        }
        .layout()?;
        if target.buffer[0] > layout.buffer.bytes {
            return Err(EncodeError::Size);
        }
        let record = parameters.slot(slot, 0)?;
        let offset = layout.buffer_offsets[0];
        Ok(Self {
            pool: layout.uma.pool.firmware,
            parameter_state: parameters.state.firmware,
            record: parameters.slots.firmware
                + u64::from(slot) * crate::fw::g18::parameter::SLOT_BYTES as u64,
            records_end: parameters.records_end(),
            metrics: record.metrics_gpu,
            scene: record.scene_address,
            ring_heap: ring_gpu - layout.heap(),
            ring: ring_gpu,
            buffer_heap: (buffer_gpu - layout.heap()) + offset,
            buffer: buffer_gpu + offset,
            buffer_bytes: target.buffer[0],
            target,
        })
    }
}

const fn w(register: u32, mode: u8, value: u64) -> RegisterWrite {
    RegisterWrite {
        register,
        value,
        mode,
    }
}

const TA: [RegisterWrite; TA_WRITES] = [
    w(0x10140, 1, 0x200),
    w(0x1c038, 1, 0),
    w(0x1c9c8, 0, 0),
    w(0x1c040, 1, 0),
    w(0x1c9d0, 0, 0),
    w(0x1c0a0, 1, 0),
    w(0x1c030, 1, 0),
    w(0x1c9c0, 0, 0),
    w(0x1c050, 1, 0x003a_0012_006b_0003),
    w(0x1c060, 1, 1),
    w(0x10148, 1, 0xa000),
    w(0x10138, 1, 0x88),
    w(0x10110, 1, 0),
    w(0x1c9b0, 0, 0),
    w(0x10118, 1, 0),
    w(0x1c9b8, 0, 0),
    w(0x1c958, 0, 1),
    w(0x1c950, 0, 0),
    w(0x1c930, 0, 0),
    w(0x1c880, 0, 0),
    w(0x1c948, 0, 0),
    w(0x1c888, 0, 0),
    w(0x1c890, 0, 1),
    w(0x1c918, 0, 0),
    w(0x1c078, 1, 0),
    w(0x1c9d8, 0, 0),
    w(0x1c088, 1, 0),
    w(0x1c9e0, 0, 0),
    w(0x16c40, 1, 0),
    w(0x1ca40, 0, 0),
    w(0x1c9a8, 0, 0x30),
    w(0x1c920, 0, 0),
    w(0x10150, 1, 0),
    w(0x1c198, 1, 0),
    w(0x1c1a0, 1, 0),
    w(0x1c1a8, 1, 0),
    w(0x1c1b0, 1, 0),
    w(0x1c1b8, 1, 0),
    w(0xa5e8, 1, 0x80018),
    w(0x1c8f8, 0, 0x10c0_8860),
    w(0x1c0b0, 1, 0x14),
    w(0x1c850, 0, 0x14),
    w(0x10130, 1, 0x88),
    w(0x10120, 1, 0x202),
    w(0x10128, 1, 0),
    w(0x101b8, 1, 0),
    w(0x1c068, 1, 0x40200c),
    w(0x1c070, 1, 0x40200c),
    w(0x1c080, 1, 0x10),
    w(0x1c0a8, 1, 0x20),
    w(0x1ca50, 0, 0),
    w(0x1ca58, 0, 0xa000),
    w(0x1ca60, 0, 0x200),
    w(0x1ca70, 0, 0x40200c),
    w(0x1ca78, 0, 0x40200c),
    w(0x1ca68, 0, 0x10),
    w(0x10170, 1, 0x100),
    w(0x10168, 1, 0x8000),
    w(0xa108, 1, 0x0000_ffff_0000_0000),
    w(0xa128, 1, 0x70_0000_0000),
    w(0xa148, 1, 0x71_0000_0000),
    w(0x1c8e0, 0, u64::MAX),
    w(0x1c8e8, 0, u64::MAX),
    w(0x1c898, 0, TA_FIELD_2142),
    w(0x101e0, 1, 0x1c),
    w(0x1c9e8, 0, 0),
    w(0x1a088, 1, 0),
    w(0x1a090, 1, 0),
    w(0x1a058, 1, 0),
    w(0x1a060, 1, 0),
    w(0x1a0b8, 1, 0),
    w(0x1a0c0, 1, 0),
    w(0x101c8, 1, 0),
    w(0x1a0e0, 1, 8),
    w(0x1a110, 1, 1),
    w(0x10798, 1, 0xff0000),
    w(0x1c830, 0, 0),
    w(0x1ca30, 0, 0),
    w(0x16c38, 1, 0),
    w(0x1c910, 0, 0),
    w(0x1ca10, 0, 0),
    w(0x11200, 1, 0),
    w(0xa348, 1, 0),
    w(0xa738, 1, 0),
    w(0x10208, 1, 0x200),
    w(0x1c9f0, 0, 0x200),
    w(0x10248, 1, 0),
    w(0xa618, 1, 0),
    w(0xa738, 1, 0),
    w(0x1c880, 0, 0),
    w(0x1c898, 0, TA_FIELD_2142 | 1),
];

const FRAGMENT_0: [RegisterWrite; FRAGMENT_WRITES[0]] = [
    w(0x8138, 1, 1),
    w(0x10008, 1, 0xa000),
    w(0x15378, 1, 0),
    w(0x15380, 1, 0),
    w(0x153b0, 1, 0),
    w(0x153b8, 1, 0),
    w(0x15368, 1, 0xffff_8000_0000_0040),
    w(0x15370, 1, 0),
    w(0x15130, 1, 0x3cdd_b3d9),
    w(0x15138, 1, 0x3cdd_b3d9),
    w(0x100a0, 1, 0),
    w(0x15068, 1, 0),
    w(0x15070, 1, 0),
    w(0x16058, 0, 0),
    w(0x10018, 1, 0x88),
    w(0x16468, 1, 0x40004),
    w(0x16030, 0, 0x40004),
    w(0x16470, 1, 0),
    w(0xa100, 1, 0x0000_ffff_0000_0000),
    w(0xa120, 1, 0x70_0000_0000),
    w(0xa140, 1, 0x71_0000_0000),
    w(0x10790, 1, 0x0000_2000_00ff_03ef),
    w(0x16098, 0, 0),
    w(0x15020, 1, 0x30c000),
    w(0x15210, 1, 0),
    w(0x15048, 1, 0x100000),
    w(0x10050, 1, 0),
    w(0xa5f0, 1, 0xa0026),
    w(0x15320, 1, 0),
    w(0x15300, 1, 0x3f80_0000),
    w(0x15308, 1, 0x300),
    w(0x15310, 1, 0),
    w(0x15318, 1, 0),
    w(0x15348, 1, 0x0404_0404),
    w(0x15350, 1, 0),
    w(0x15328, 1, 0),
    w(0x15330, 1, 0),
    w(0x15338, 1, 0),
    w(0x15340, 1, 0),
    w(0x15230, 1, 0),
    w(0x15220, 1, 0),
    w(0x15238, 1, 0),
    w(0x15228, 1, 0),
    w(0x15400, 1, 0),
    w(0x15420, 1, 0),
    w(0x15408, 1, 0),
    w(0x15428, 1, 0),
    w(0x153c0, 1, 0),
    w(0x15410, 1, 0),
    w(0x153c8, 1, 0),
    w(0x15430, 1, 0),
    w(0x153d0, 1, 0),
    w(0x15418, 1, 0),
    w(0x153d8, 1, 0),
    w(0x15438, 1, 0),
    w(0x16428, 1, 0),
    w(0x16060, 0, 0),
    w(0x16430, 1, 0),
    w(0x10038, 1, 0xc10280),
    w(0x16020, 0, 0),
    w(0x16450, 1, 0),
    w(0x15358, 1, 0),
    w(0x16138, 0, 0x8860),
    w(0x16460, 1, 0),
    w(0x16090, 0, 0),
    w(0x101e8, 1, 0x1c),
    w(0x160a8, 0, 0),
    w(0x16068, 0, 0),
    w(0x1a098, 1, 0),
    w(0x1a0a0, 1, 0),
    w(0x1a068, 1, 0),
    w(0x1a070, 1, 0),
    w(0x1a0c8, 1, 0),
    w(0x1a0d0, 1, 0),
    w(0x101c0, 1, 0),
    w(0x1a0e8, 1, 8),
    w(0x1a118, 1, 1),
    w(0x160e0, 0, 0),
    w(0x111f8, 1, 0),
    w(0xa340, 1, 0),
    w(0x1c838, 0, 0),
    w(0x1ca28, 0, 0),
    w(0xa740, 1, 3),
    w(0x10210, 1, 0x200),
    w(0x10420, 0, 0x200),
    w(0x10250, 1, 0),
    w(0xa620, 1, 0),
    w(0x8130, 1, 1),
    w(0xa740, 1, 0),
    w(0x16020, 0, 1),
    w(0x160a8, 0, 0x20),
    w(0x16068, 0, 0x40000),
];

const FRAGMENT_1: [RegisterWrite; FRAGMENT_WRITES[1]] = [
    w(0x15378, 1, 0),
    w(0x15380, 1, 0),
    w(0x153b0, 1, 0),
    w(0x153b8, 1, 0),
    w(0x10038, 1, 0x210280),
    w(0x15330, 1, 0),
    w(0x153c8, 1, 0),
    w(0x15340, 1, 0),
    w(0x153d8, 1, 0),
    w(0x15420, 1, 0),
    w(0x15430, 1, 0),
    w(0x15428, 1, 0),
    w(0x15438, 1, 0),
    w(0x15220, 1, 0),
    w(0x15228, 1, 0),
    w(0x15318, 1, 0),
    w(0x15348, 1, 0x0404_0404),
];

const FRAGMENT_2: [RegisterWrite; FRAGMENT_WRITES[2]] = [
    w(0x15378, 1, 0),
    w(0x15380, 1, 0),
    w(0x153b0, 1, 0),
    w(0x153b8, 1, 0),
    w(0x15368, 1, 0xffff_8000_0000_0040),
    w(0x15370, 1, 0),
    w(0x10038, 1, 0x200280),
    w(0x15330, 1, 0),
    w(0x153c8, 1, 0),
    w(0x15340, 1, 0),
    w(0x153d8, 1, 0),
    w(0x15420, 1, 0),
    w(0x15430, 1, 0),
    w(0x15428, 1, 0),
    w(0x15438, 1, 0),
    w(0x15220, 1, 0),
    w(0x15228, 1, 0),
    w(0x15308, 1, 0x300),
    w(0x15328, 1, 0),
    w(0x153c0, 1, 0),
    w(0x15338, 1, 0),
    w(0x153d0, 1, 0),
    w(0x15318, 1, 0),
    w(0x15348, 1, 0x0404_0404),
];

const FRAGMENT_3: [RegisterWrite; FRAGMENT_WRITES[3]] = [
    w(0x15368, 1, 0xffff_8000_0000_0040),
    w(0x15370, 1, 0),
    w(0x10038, 1, 0x200280),
    w(0x15308, 1, 0x300),
    w(0x153b0, 1, 0),
    w(0x153b8, 1, 0),
    w(0x15328, 1, 0),
    w(0x153c0, 1, 0),
    w(0x15338, 1, 0),
    w(0x153d0, 1, 0),
    w(0x15318, 1, 0),
    w(0x15348, 1, 0x0404_0404),
];

/// Replaces the write at `index`, which must name the same register in the same mode.
fn place(
    writes: &mut [RegisterWrite],
    index: usize,
    write: RegisterWrite,
) -> Result<(), EncodeError> {
    let slot = writes.get_mut(index).ok_or(EncodeError::Index)?;
    if slot.register != write.register {
        return Err(EncodeError::Register);
    }
    if slot.mode != write.mode {
        return Err(EncodeError::Mode);
    }
    *slot = write;
    Ok(())
}

fn set(
    writes: &mut [RegisterWrite],
    index: usize,
    register: u32,
    value: u64,
) -> Result<(), EncodeError> {
    let slot = writes.get_mut(index).ok_or(EncodeError::Index)?;
    if slot.register != register {
        return Err(EncodeError::Register);
    }
    slot.value = value;
    Ok(())
}

/// The form in which vertex register 0x1c910 names the scene's metrics.
fn metrics_register(metrics: u64) -> u64 {
    let bias = if metrics & METRICS_HIGH == 0 {
        METRICS_BIAS
    } else {
        0
    };
    ((metrics.wrapping_add(bias) & 0x7f_ffff_fffe) | ((metrics >> 3) & 0x80_0000_0000)) | 1
}

#[derive(Debug, Clone)]
pub(crate) struct Frame {
    input: Input,
    user: User,
    owned: Owned,
    ta: [RegisterWrite; TA_WRITES],
    fragment_0: [RegisterWrite; FRAGMENT_WRITES[0]],
    fragment_1: [RegisterWrite; FRAGMENT_WRITES[1]],
    fragment_2: [RegisterWrite; FRAGMENT_WRITES[2]],
    fragment_3: [RegisterWrite; FRAGMENT_WRITES[3]],
}

impl Frame {
    pub(crate) fn new(
        owned: &Owned,
        carve: &Carve,
        input: &Input,
        user: &User,
    ) -> Result<Self, EncodeError> {
        let mut result = Self {
            input: *input,
            user: *user,
            owned: *owned,
            ta: TA,
            fragment_0: FRAGMENT_0,
            fragment_1: FRAGMENT_1,
            fragment_2: FRAGMENT_2,
            fragment_3: FRAGMENT_3,
        };
        result.initialize(owned, carve, input, user)?;
        Ok(result)
    }

    pub(crate) fn initialize(
        &mut self,
        owned: &Owned,
        carve: &Carve,
        input: &Input,
        user: &User,
    ) -> Result<(), EncodeError> {
        if input.context >= 64 || input.context_generation >= 1 << 58 || input.pool_slot >= 1 << 16
        {
            return Err(EncodeError::Index);
        }
        let layout = Target {
            width: input.width,
            height: input.height,
            ..TARGET
        }
        .layout()?;
        if owned.target != layout || carve.bytes != layout.ring {
            return Err(EncodeError::Size);
        }
        if owned.scene & 0x3f != 0 || owned.buffer_bytes != layout.buffer[0] {
            return Err(EncodeError::Alignment);
        }
        let geometry = Geometry::new(input.width, input.height)?;

        self.input = *input;
        self.user = *user;
        self.owned = *owned;
        self.ta = TA;
        let ta = &mut self.ta;
        for (index, write) in [1, 2, 6, 7, 24, 25]
            .into_iter()
            .zip(carve.ta_registers(owned.ring_heap)?)
        {
            place(ta, index, write)?;
        }
        for (index, write) in [44, 45, 50].into_iter().zip(geometry.ta_registers()) {
            place(ta, index, write)?;
        }
        set(
            ta,
            38,
            0xa5e8,
            if input.rasterization_disabled {
                0x60010
            } else {
                0x80018
            },
        )?;
        for (index, register, value) in [
            (5, 0x1c0a0, owned.buffer_heap),
            (12, 0x10110, user.ta_10110),
            (13, 0x1c9b0, user.ta_10110),
            (14, 0x10118, user.ta_10118),
            (15, 0x1c9b8, user.ta_10118),
            (17, 0x1c950, user.ta_1c950),
            (19, 0x1c880, user.ta_1c880[0]),
            (40, 0x1c0b0, u64::from(layout.field_24)),
            (41, 0x1c850, u64::from(layout.field_24)),
            (46, 0x1c068, u64::from(layout.field_264[0])),
            (47, 0x1c070, u64::from(layout.field_264[1])),
            (48, 0x1c080, u64::from(layout.field_272)),
            (49, 0x1c0a8, u64::from(layout.field_272) * 2),
            (53, 0x1ca70, u64::from(layout.field_264[0])),
            (54, 0x1ca78, u64::from(layout.field_264[1])),
            (55, 0x1ca68, u64::from(layout.field_272)),
            (76, 0x1c830, u64::from(input.parameter_id)),
            (77, 0x1ca30, owned.scene),
            (78, 0x16c38, owned.scene),
            (79, 0x1c910, metrics_register(owned.metrics)),
            (80, 0x1ca10, input.ta.token),
            (81, 0x11200, input.ta.token),
            (82, 0xa348, input.ta.token),
            (84, 0x10208, u64::from(input.context) << 8),
            (85, 0x1c9f0, u64::from(input.context) << 8),
            (86, 0x10248, u64::from(input.pool_slot)),
            (89, 0x1c880, user.ta_1c880[1]),
        ] {
            set(ta, index, register, value)?;
        }

        self.fragment_0 = FRAGMENT_0;
        let fragment_0 = &mut self.fragment_0;
        for (index, write) in [22, 55, 56, 57]
            .into_iter()
            .zip(carve.fragment_registers(owned.ring, layout.field_24)?)
        {
            place(fragment_0, index, write)?;
        }
        for (index, write) in [17, 24, 67]
            .into_iter()
            .zip(geometry.fragment_registers(TILE_CONTROL))
        {
            place(fragment_0, index, write)?;
        }
        let zls = user.zls;
        let r_10790 = if user.fragment_varyings_mode & 2 != 0 {
            0x0000_2000_00ff_0010
        } else {
            0x0000_2000_00ff_03ef
        };
        let (r_10050, r_a5f0) = if user.fragment_varyings_mode & 1 != 0 {
            (0x0010_0000, 0x000a_002a)
        } else {
            (0, 0x000a_0026)
        };
        for (index, register, value) in [
            (3, 0x15380, user.fragment_15380),
            (5, 0x153b8, user.fragment_15380),
            (7, 0x15370, user.fragment_15370[0]),
            (8, 0x15130, u64::from(layout.field_200[0])),
            (9, 0x15138, u64::from(layout.field_200[1])),
            (15, 0x16468, u64::from(layout.field_188)),
            (16, 0x16030, u64::from(layout.field_188)),
            (21, 0x10790, r_10790),
            (26, 0x10050, r_10050),
            (27, 0xa5f0, r_a5f0),
            (28, 0x15320, u64::from(zls.isp_zls_pixels)),
            (29, 0x15300, u64::from(zls.isp_bgobjdepth)),
            (30, 0x15308, u64::from(zls.isp_bgobjvals)),
            (32, 0x15318, zls.zls_ctrl),
            (35, 0x15328, zls.depth_base),
            (36, 0x15330, zls.depth_base),
            (37, 0x15338, zls.stencil_base),
            (38, 0x15340, zls.stencil_base),
            (47, 0x153c0, zls.depth_comp_base),
            (49, 0x153c8, zls.depth_comp_base),
            (51, 0x153d0, zls.stencil_comp_base),
            (53, 0x153d8, zls.stencil_comp_base),
            (63, 0x16460, user.fragment_16460),
            (64, 0x16090, user.fragment_16460),
            (77, 0x160e0, input.fragment.token),
            (78, 0x111f8, input.fragment.token),
            (79, 0xa340, input.fragment.token),
            (80, 0x1c838, u64::from(input.parameter_id)),
            (81, 0x1ca28, owned.scene),
            (83, 0x10210, u64::from(input.context) << 8),
            (84, 0x10420, u64::from(input.context) << 8),
            (85, 0x10250, u64::from(input.pool_slot)),
        ] {
            set(fragment_0, index, register, value)?;
        }
        self.fragment_1 = FRAGMENT_1;
        let fragment_1 = &mut self.fragment_1;
        for (index, register, value) in [
            (1, 0x15380, user.fragment_15380),
            (3, 0x153b8, user.fragment_15380),
            (5, 0x15330, zls.depth_base),
            (6, 0x153c8, zls.depth_comp_base),
            (7, 0x15340, zls.stencil_base),
            (8, 0x153d8, zls.stencil_comp_base),
            (15, 0x15318, zls.zls_ctrl),
        ] {
            set(fragment_1, index, register, value)?;
        }
        self.fragment_2 = FRAGMENT_2;
        let fragment_2 = &mut self.fragment_2;
        for (index, register, value) in [
            (1, 0x15380, user.fragment_15380),
            (3, 0x153b8, user.fragment_15380),
            (5, 0x15370, user.fragment_15370[1]),
            (7, 0x15330, zls.depth_base),
            (8, 0x153c8, zls.depth_comp_base),
            (9, 0x15340, zls.stencil_base),
            (10, 0x153d8, zls.stencil_comp_base),
            (17, 0x15308, u64::from(zls.isp_bgobjvals)),
            (18, 0x15328, zls.depth_base),
            (19, 0x153c0, zls.depth_comp_base),
            (20, 0x15338, zls.stencil_base),
            (21, 0x153d0, zls.stencil_comp_base),
            (22, 0x15318, zls.zls_ctrl),
        ] {
            set(fragment_2, index, register, value)?;
        }
        self.fragment_3 = FRAGMENT_3;
        let fragment_3 = &mut self.fragment_3;
        for (index, register, value) in [
            (1, 0x15370, user.fragment_15370[1]),
            (3, 0x15308, u64::from(zls.isp_bgobjvals)),
            (5, 0x153b8, user.fragment_15380),
            (6, 0x15328, zls.depth_base),
            (7, 0x153c0, zls.depth_comp_base),
            (8, 0x15338, zls.stencil_base),
            (9, 0x153d0, zls.stencil_comp_base),
            (10, 0x15318, zls.zls_ctrl),
        ] {
            set(fragment_3, index, register, value)?;
        }

        Ok(())
    }

    pub(crate) fn ta_writes(&self) -> &[RegisterWrite; TA_WRITES] {
        &self.ta
    }

    pub(crate) fn fragment_phases(&self) -> [&[RegisterWrite]; fragment::PHASES] {
        [
            &self.fragment_0,
            &self.fragment_1,
            &self.fragment_2,
            &self.fragment_3,
        ]
    }

    pub(crate) fn ta(&self) -> ta::Work<'_> {
        let (input, owned) = (&self.input, &self.owned);
        let job = &input.ta;
        ta::Work {
            work: job.work,
            sequence: job.sequence,
            context: input.context,
            notifier: job.notifier,
            stamp: ta::Stamp {
                address: job.stamp.address,
                firmware_address: job.stamp.firmware_address,
                value: job.stamp.value,
                slot: job.stamp.slot,
            },
            pool: owned.pool,
            time_cell: input.time_cells[0],
            parameter_buffer: ta::ParameterBuffer {
                id: input.parameter_id,
                state: owned.parameter_state,
                record: owned.record,
                records_end: owned.records_end,
                field_28: 0,
            },
            writes: &self.ta,
            hardware_writes: HARDWARE_WRITES,
            field_72: 0,
            field_1920: owned.buffer,
            field_1928: owned.buffer_bytes,
            field_1948: u64::from(input.fragment.queue)
                | (u64::from(input.fragment.stamp.value) << 32),
            field_1956: false,
            field_1960: u64::from(input.fragment.timestamp),
            field_1968: 1,
            field_1974: 0,
            field_1982: 0,
            field_2006: self.user.ta_1c880[1],
            field_2142: TA_FIELD_2142,
            field_2154: false,
            field_2158: (job.token >> 32) as u32,
            field_2162: 0,
            field_2166: u32::MAX,
            field_2194: false,
            field_2202: input.rasterization_disabled,
            field_2206: false,
            field_2238: 0,
            field_2242: false,
            field_2246: TIMESTAMP_FLAGS | u64::from(job.timestamp),
            field_2254: job.token & 0xffff_ffff,
            field_2262: 0,
            field_2318: [0; 2],
            field_2334: 0,
            field_2342: 0,
            field_2358: true,
            field_2359: input.context_cookie(),
            field_2399: [0; 4],
            field_2431: 0,
        }
    }

    pub(crate) fn fragment(&self) -> fragment::Work<'_> {
        let (input, owned, user) = (&self.input, &self.owned, &self.user);
        let job = &input.fragment;
        let target = &owned.target;
        let first = &self.fragment_0;
        let mut field_7512 = [0; 64];
        field_7512[36] = first[6].value;
        field_7512[37] = user.fragment_15370[0];
        field_7512[42] = self.fragment_2[4].value;
        field_7512[43] = user.fragment_15370[1];
        field_7512[44] = user.zls.zls_ctrl;
        field_7512[45] = first[33].value;
        field_7512[46] = user.zls.depth_base;
        field_7512[49] = user.zls.depth_base;
        field_7512[50] = user.zls.depth_base;
        field_7512[52] = user.zls.stencil_base;
        field_7512[55] = user.zls.stencil_base;
        field_7512[56] = user.zls.stencil_base;
        field_7512[61] = first[23].value;
        field_7512[62] = first[24].value;
        field_7512[63] = first[25].value;
        fragment::Work {
            work: job.work,
            sequence: job.sequence,
            context: input.context,
            notifier: job.notifier,
            stamp: fragment::Stamp {
                address: job.stamp.address,
                firmware_address: job.stamp.firmware_address,
                value: job.stamp.value,
                slot: job.stamp.slot,
            },
            pool: owned.pool,
            time_cells: input.time_cells,
            parameter_buffer: fragment::ParameterBuffer {
                state: owned.parameter_state,
                record: owned.record,
                records_end: owned.records_end,
            },
            phases: self.fragment_phases(),
            hardware_writes: HARDWARE_WRITES,
            field_130: FRAGMENT_FIELD_130,
            field_64: first[55].value,
            field_72: target.field_176,
            field_80: target.field_184,
            field_84: target.field_188,
            field_88: 0,
            field_96: [
                0,
                u64::from(target.field_200[0]) | (u64::from(target.field_200[1]) << 32),
            ],
            field_112: 0,
            field_120: target.field_280,
            field_144: 1,
            field_7456: user.fragment_7456,
            field_7472: user.fragment_7472,
            field_7488: 0,
            field_7504: 0,
            field_7512,
            field_8024: first[58].value,
            field_8040: 0,
            field_8048: 0,
            field_8052: [0, user.fragment_15380],
            field_8072: 0,
            field_8080: 0,
            field_8084: [0, user.fragment_15380],
            field_8104: first[29].value | (first[30].value << 32),
            field_8112: 8,
            field_8128: 0,
            field_8136: 0,
            field_8144: u64::from(user.zls.isp_zls_pixels),
            field_8444: false,
            field_8448: false,
            field_8452: false,
            field_8456: (job.token >> 32) as u32,
            field_8460: 0,
            field_8464: u32::MAX,
            field_8484: [true, true, false, false],
            field_8504: false,
            field_8536: 0,
            field_8540: 0,
            field_8544: TIMESTAMP_FLAGS | u64::from(job.timestamp),
            field_8552: job.token & 0xffff_ffff,
            field_8560: 0,
            field_8564: false,
            field_8568: [0; 2],
            field_8584: 0,
            field_8616: [0; 2],
            field_8632: 0,
            field_8640: 0,
            field_8656: true,
            field_8657: input.context_cookie(),
            field_8697: 1,
            field_8701: 1,
            field_8702: [0; 4],
            field_8734: 0,
        }
    }
}
