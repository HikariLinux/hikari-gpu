// SPDX-License-Identifier: MIT

//! Queue configuration commands for the G18 hardware scheduler.
//!
//! Fields named by offset are written by the platform's driver from a source that is known but
//! whose meaning is not; their documentation names that source.

use super::{put, EncodeError};

pub(crate) const CONFIG_BYTES: usize = 152;
const CONFIG_UPDATE: u64 = 15;
const NONE_32: u32 = u32::MAX;
const NONE_64: u64 = u64::MAX;
const CONTEXTS: u32 = 64;
const POOL_SLOTS: u32 = 1 << 16;

#[derive(Debug, Copy, Clone)]
#[repr(u32)]
pub(crate) enum DataMaster {
    Vertex = 0,
    Fragment = 1,
    Compute = 2,
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct QueueConfig {
    pub(crate) gpu_address: u64,
    pub(crate) firmware_address: u64,
    pub(crate) id: u16,
    pub(crate) priority: u8,
    pub(crate) data_master: DataMaster,
}

pub(crate) fn priority_code(priority: u8) -> Result<u8, EncodeError> {
    if priority > 3 {
        return Err(EncodeError::Priority);
    }
    Ok((4 - priority) * 3 - 2)
}

/// Memory pool a queue's jobs take shader private memory from.
#[derive(Debug, Copy, Clone)]
pub(crate) struct Pool {
    /// Firmware address of the pool's 160-byte state.
    pub(crate) state: u64,
    /// Index of the pool's entry in the hardware table.
    pub(crate) slot: u32,
    /// Prepared free-list generation. None skips the firmware pool association.
    pub(crate) field_62: Option<u64>,
}

/// Parameter buffer a vertex queue's jobs write to.
#[derive(Debug, Copy, Clone)]
pub(crate) struct ParameterBuffer {
    /// Firmware address of the parameter buffer's 192-byte state.
    pub(crate) state: u64,
    /// Index of the parameter buffer's entry in the hardware table.
    pub(crate) id: u32,
    /// Word at +104 of the parameter buffer manager.
    pub(crate) field_130: u64,
    /// Word at +5496 of the job's descriptor. Both captures hold the fragment queue's id.
    pub(crate) field_142: u32,
}

/// Configuration sent with a render queue's job.
#[derive(Debug, Copy, Clone)]
pub(crate) struct RenderConfig {
    pub(crate) data_master: DataMaster,
    pub(crate) gpu_address: u64,
    pub(crate) firmware_address: u64,
    pub(crate) id: u16,
    pub(crate) priority: u8,
    /// Set in the command that first registers a queue. Both captures, taken from queues
    /// already registered, hold 0.
    pub(crate) initial: bool,
    /// GPU context the queue's jobs run in.
    pub(crate) context: u32,
    /// The value a hardware queue entry of this queue carries as its QoS.
    pub(crate) qos: u8,
    pub(crate) pool: Option<Pool>,
    pub(crate) parameter_buffer: Option<ParameterBuffer>,
    /// Byte at +3754 of the job's descriptor.
    pub(crate) field_38: bool,
    /// Word at +3760 of the job's descriptor. Both captures hold the job's timestamp less one.
    pub(crate) field_42: u64,
    /// Firmware address of the command queue's slot in the pooled per-queue state.
    pub(crate) field_74: u64,
    /// Byte at +3770 of the job's descriptor.
    pub(crate) field_82: bool,
    /// Results of two calls on the object at +3696 of the job's descriptor.
    pub(crate) field_90: u32,
    pub(crate) field_94: u32,
    /// Byte at +3753 of the job's descriptor.
    pub(crate) field_98: bool,
    /// Result of a call on the object at +88 of the job's descriptor.
    pub(crate) field_102: u32,
    /// Byte at +3743 and word at +3744 of the job's descriptor.
    pub(crate) field_110: bool,
    pub(crate) field_114: u64,
}

struct Fields {
    gpu_address: u64,
    firmware_address: u64,
    id: u16,
    priority: u8,
    initial: bool,
    data_master: DataMaster,
    context: u32,
    qos: u32,
    pool: Option<Pool>,
    parameter_buffer: Option<ParameterBuffer>,
    field_38: bool,
    field_42: u64,
    field_74: u64,
    field_82: bool,
    field_90: u32,
    field_94: u32,
    field_98: bool,
    field_102: u32,
    field_110: bool,
    field_114: u64,
}

fn validate_pool(pool: &Pool) -> Result<(), EncodeError> {
    if pool.state == 0 {
        return Err(EncodeError::Address);
    }
    if pool.slot >= POOL_SLOTS || pool.field_62 == Some(NONE_64) {
        return Err(EncodeError::Index);
    }
    Ok(())
}

fn validate_parameter_buffer(buffer: &ParameterBuffer) -> Result<(), EncodeError> {
    if buffer.state == 0 {
        return Err(EncodeError::Address);
    }
    if buffer.id == NONE_32 || buffer.field_142 == NONE_32 || buffer.field_130 == NONE_64 {
        return Err(EncodeError::Index);
    }
    Ok(())
}

fn encode(output: &mut [u8; CONFIG_BYTES], fields: &Fields) -> Result<(), EncodeError> {
    priority_code(fields.priority)?;
    if fields.context >= CONTEXTS {
        return Err(EncodeError::Index);
    }
    if let Some(pool) = &fields.pool {
        validate_pool(pool)?;
    }
    if let Some(buffer) = &fields.parameter_buffer {
        validate_parameter_buffer(buffer)?;
    }
    let (pool_state, pool_slot, field_62) = match fields.pool {
        Some(pool) => (pool.state, pool.slot, pool.field_62.unwrap_or(NONE_64)),
        None => (0, NONE_32, NONE_64),
    };
    let (buffer_state, buffer_id, field_130, field_142) = match fields.parameter_buffer {
        Some(buffer) => (buffer.state, buffer.id, buffer.field_130, buffer.field_142),
        None => (0, NONE_32, NONE_64, NONE_32),
    };

    output.fill(0);
    put(output, 0, CONFIG_UPDATE.to_le_bytes());
    put(output, 8, fields.gpu_address.to_le_bytes());
    put(output, 16, fields.firmware_address.to_le_bytes());
    put(output, 24, fields.id.to_le_bytes());
    put(output, 26, u32::from(fields.initial).to_le_bytes());
    put(output, 30, u32::from(fields.priority).to_le_bytes());
    put(output, 34, (fields.data_master as u32).to_le_bytes());
    put(output, 38, u32::from(fields.field_38).to_le_bytes());
    put(output, 42, fields.field_42.to_le_bytes());
    put(output, 50, fields.context.to_le_bytes());
    put(output, 54, pool_state.to_le_bytes());
    put(output, 62, field_62.to_le_bytes());
    put(output, 70, pool_slot.to_le_bytes());
    put(output, 74, fields.field_74.to_le_bytes());
    put(output, 82, u32::from(fields.field_82).to_le_bytes());
    put(output, 86, fields.qos.to_le_bytes());
    put(output, 90, fields.field_90.to_le_bytes());
    put(output, 94, fields.field_94.to_le_bytes());
    put(output, 98, u32::from(fields.field_98).to_le_bytes());
    put(output, 102, fields.field_102.to_le_bytes());
    put(output, 110, u32::from(fields.field_110).to_le_bytes());
    put(output, 114, fields.field_114.to_le_bytes());
    put(output, 122, buffer_state.to_le_bytes());
    put(output, 130, field_130.to_le_bytes());
    put(output, 138, buffer_id.to_le_bytes());
    put(output, 142, field_142.to_le_bytes());
    Ok(())
}

/// Encodes the command that first registers a queue that has no pool and no parameter buffer.
pub(crate) fn encode_config(
    output: &mut [u8; CONFIG_BYTES],
    config: &QueueConfig,
) -> Result<(), EncodeError> {
    encode(
        output,
        &Fields {
            gpu_address: config.gpu_address,
            firmware_address: config.firmware_address,
            id: config.id,
            priority: config.priority,
            initial: true,
            data_master: config.data_master,
            context: 0,
            qos: 0,
            pool: None,
            parameter_buffer: None,
            field_38: false,
            field_42: 0,
            field_74: 0,
            field_82: false,
            field_90: 0,
            field_94: 0,
            field_98: false,
            field_102: 0,
            field_110: false,
            field_114: 0,
        },
    )
}

pub(crate) fn encode_render_config(
    output: &mut [u8; CONFIG_BYTES],
    config: &RenderConfig,
) -> Result<(), EncodeError> {
    match config.data_master {
        DataMaster::Compute => return Err(EncodeError::Mode),
        DataMaster::Fragment if config.parameter_buffer.is_some() => return Err(EncodeError::Mode),
        _ => {}
    }
    encode(
        output,
        &Fields {
            gpu_address: config.gpu_address,
            firmware_address: config.firmware_address,
            id: config.id,
            priority: config.priority,
            initial: config.initial,
            data_master: config.data_master,
            context: config.context,
            qos: config.qos.into(),
            pool: config.pool,
            parameter_buffer: config.parameter_buffer,
            field_38: config.field_38,
            field_42: config.field_42,
            field_74: config.field_74,
            field_82: config.field_82,
            field_90: config.field_90,
            field_94: config.field_94,
            field_98: config.field_98,
            field_102: config.field_102,
            field_110: config.field_110,
            field_114: config.field_114,
        },
    )
}

pub(crate) const QUEUE_ENTRIES: usize = 256;
pub(crate) const ENTRY_BYTES: usize = 512;
pub(crate) const KICK_BYTES: usize = 24;
const HARDWARE_ADDRESS: u64 = (1 << 43) - (1 << 5);
const ADD_KICKS: u32 = 14;

/// Value of the hardware configuration register for a queue at `gpu_address`.
pub(crate) fn hardware_config(
    gpu_address: u64,
    priority: u8,
    data_master: DataMaster,
) -> Result<u64, EncodeError> {
    if gpu_address == 0 || gpu_address & !HARDWARE_ADDRESS != 0 {
        return Err(EncodeError::Address);
    }
    Ok(gpu_address | u64::from(priority_code(priority)?) << 54 | (data_master as u64 + 1) << 60)
}

pub(crate) fn encode_kicks(
    output: &mut [u8; KICK_BYTES],
    queue: &QueueConfig,
    count: u16,
    timestamp: u64,
) -> Result<(), EncodeError> {
    priority_code(queue.priority)?;
    output.fill(0);
    put(output, 0, ADD_KICKS.to_le_bytes());
    put(output, 4, queue.id.to_le_bytes());
    put(output, 6, count.to_le_bytes());
    output[8] = queue.priority;
    put(output, 9, timestamp.to_le_bytes());
    put(output, 17, (queue.data_master as u32).to_le_bytes());
    Ok(())
}

/// Work that a hardware queue entry starts.
#[derive(Debug, Copy, Clone)]
pub(crate) struct Kick<'a> {
    pub(crate) priority: u8,
    /// Number of the job in its queue, from 1, which the firmware reports as its timestamp.
    /// The entry's position in the queue is this number modulo the queue's length.
    pub(crate) timestamp: u64,
    /// Firmware address of the work command.
    pub(crate) work: u64,
    /// Firmware address of the firmware queue the work command is in.
    pub(crate) queue: u64,
    pub(crate) qos: u8,
    /// Bank and channel of the memory pool events the job may raise.
    pub(crate) uma_bank: u32,
    pub(crate) uma_channel: u32,
    /// GPU address and length of each register phase of the work command.
    pub(crate) phases: &'a [(u64, u8)],
}

const KICK_NO_PIPELINE_DEPENDENCY: u64 = (1 << 54) - 1;
const KICK_UMA_BANKS: u32 = 3;
const KICK_UMA_EVENTS: usize = 296;
const KICK_REFERENCES: usize = 328;
const TIMESTAMP_LIMIT: u64 = 1 << 40;

#[derive(Debug, Copy, Clone)]
pub(crate) struct Parent {
    pub(crate) timestamp: u64,
    pub(crate) queue_id: u8,
    pub(crate) dependency_type: u8,
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct Work<'a> {
    pub(crate) priority: u8,
    pub(crate) timestamp: u64,
    pub(crate) queue_id: u8,
    pub(crate) command: u64,
    pub(crate) queue: u64,
    pub(crate) qos: u8,
    pub(crate) qos_parameter: u8,
    pub(crate) parents: &'a [Parent],
    pub(crate) events: [u64; 4],
    pub(crate) phases: &'a [(u64, u8)],
}

/// Byte offset in a hardware queue of the entry for `timestamp`. The queue is a ring.
pub(crate) fn entry_offset(timestamp: u64) -> usize {
    (timestamp % QUEUE_ENTRIES as u64) as usize * ENTRY_BYTES
}

pub(crate) fn encode_entry(
    output: &mut [u8; ENTRY_BYTES],
    kick: &Kick<'_>,
) -> Result<(), EncodeError> {
    priority_code(kick.priority)?;
    if kick.uma_bank >= KICK_UMA_BANKS || kick.uma_channel >= 64 {
        return Err(EncodeError::Index);
    }
    let predecessor = kick.timestamp.checked_sub(1).ok_or(EncodeError::Index)?;
    let parents = [Parent {
        timestamp: predecessor,
        queue_id: 0,
        dependency_type: 1,
    }];
    let mut events = [0; 4];
    events[kick.uma_bank as usize] = 1u64 << kick.uma_channel;
    encode_work(
        output,
        &Work {
            priority: kick.priority,
            timestamp: kick.timestamp,
            queue_id: 0,
            command: kick.work,
            queue: kick.queue,
            qos: kick.qos,
            qos_parameter: 8,
            parents: &parents,
            events,
            phases: kick.phases,
        },
    )
}

pub(crate) fn encode_work(
    output: &mut [u8; ENTRY_BYTES],
    work: &Work<'_>,
) -> Result<(), EncodeError> {
    priority_code(work.priority)?;
    if work.timestamp == 0 || work.timestamp >= TIMESTAMP_LIMIT || work.queue_id >= 128 {
        return Err(EncodeError::Index);
    }
    if work.qos_parameter >= 32 {
        return Err(EncodeError::Priority);
    }
    if work.parents.is_empty() || work.parents.len() > 32 {
        return Err(EncodeError::EntryCount);
    }
    let mut valid = 0u32;
    let mut types = 0u64;
    for (index, parent) in work.parents.iter().enumerate() {
        if parent.timestamp >= TIMESTAMP_LIMIT || parent.queue_id >= 128 {
            return Err(EncodeError::Index);
        }
        if !(1..=3).contains(&parent.dependency_type) {
            return Err(EncodeError::Mode);
        }
        valid |= 1 << index;
        types |= u64::from(parent.dependency_type) << (2 * index);
    }
    let mut references = [0; super::rce::REFERENCES_BYTES];
    super::rce::encode_references(&mut references, 0, work.phases)?;

    output.fill(0);
    put(
        output,
        0,
        (u64::from(work.priority) << 59 | u64::from(work.queue_id) << 42 | work.timestamp << 2)
            .to_le_bytes(),
    );
    put(output, 16, work.command.to_le_bytes());
    put(output, 24, work.queue.to_le_bytes());
    put(
        output,
        32,
        (u64::from(valid)
            | u64::from(work.qos) << 32
            | u64::from(work.qos_parameter) << 40
            | 0xffff << 48)
            .to_le_bytes(),
    );
    for (index, parent) in work.parents.iter().enumerate() {
        put(
            output,
            40 + index * 8,
            (parent.timestamp | u64::from(parent.queue_id) << 40).to_le_bytes(),
        );
    }
    for (index, event) in work.events.iter().enumerate() {
        put(output, KICK_UMA_EVENTS + index * 8, event.to_le_bytes());
    }
    put(output, KICK_REFERENCES, references);
    put(output, 376, KICK_NO_PIPELINE_DEPENDENCY.to_le_bytes());
    put(output, 384, types.to_le_bytes());
    Ok(())
}
