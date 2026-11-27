// SPDX-License-Identifier: MIT

//! Where the buffers of one render frame go when the host window serves rendering only.
//!
//! Three address domains appear and are never interchangeable: firmware addresses in the host
//! window, full GPU addresses, and heap-relative GPU offsets (`full - heap.base`). Queues,
//! work commands, stamps and notifiers remain owned by the kernel allocators. Hardware queue
//! extents are checked against the host window and the reserved GPU ranges.

use core::ops::Range;

use crate::fw::g18::{
    compute::Completion,
    target::{self, Ring, Target},
    uma, EncodeError,
};

use super::{
    layout::{Placement, PAGE},
    parameters::{Parameters, Sizes},
};

const UMA_BLOCK_ALIGNMENT: u64 = 1 << 20;
pub(crate) const CODE_BASE: u64 = 0x10_0000_0000;

// Native code-pool user addresses omit the range base.
pub(crate) fn user_gpu_address(address: u64) -> u64 {
    if address < CODE_BASE {
        CODE_BASE + address
    } else {
        address
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum Error {
    /// The host window is empty or not whole pages.
    Window,
    /// A firmware range is misaligned, outside the host window, or too small.
    Firmware,
    /// A GPU address or range is misaligned, wraps, or is too small.
    Gpu,
    /// Two ranges that must be disjoint intersect.
    Overlap,
    /// A hardware queue has no GPU address, is empty, or lies in the host window.
    Queue,
    Size,
    Target(EncodeError),
    Parameters,
}

/// A queue of the kernel allocators.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Queue {
    /// Firmware address of the queue.
    pub(crate) queue: u64,
    pub(crate) hardware_queue: Placement,
    pub(crate) completion: Completion,
}

/// GPU heap whose offsets the firmware descriptors and hardware tables name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Heap {
    pub(crate) base: u64,
    /// Full GPU addresses the layout may hand out.
    pub(crate) range: Range<u64>,
}

/// Full GPU addresses of the scheduler's memory pool.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct UmaGpu {
    pub(crate) ring: u64,
    pub(crate) block_table: u64,
    pub(crate) blocks: [u64; uma::BLOCKS],
}

#[derive(Debug, Clone)]
pub(crate) struct Config {
    /// The host window. Both firmware ranges below must lie inside it.
    pub(crate) window: Range<u64>,
    pub(crate) uma_firmware: Range<u64>,
    pub(crate) firmware: Range<u64>,
    pub(crate) heap: Heap,
    /// GPU addresses of user shaders and pools, which the layout never hands out.
    pub(crate) user: Range<u64>,
    pub(crate) uma_gpu: UmaGpu,
    pub(crate) uma_ring_bytes: u64,
    pub(crate) ta: Queue,
    pub(crate) fragment: Queue,
    pub(crate) target: Target,
    pub(crate) ring_tail: bool,
    pub(crate) parameters: Sizes,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Uma {
    pub(crate) pool: Placement,
    pub(crate) ring: Placement,
    pub(crate) block_table: Placement,
    pub(crate) growth: Placement,
    pub(crate) blocks: [Placement; uma::BLOCKS],
}

/// One GPU mapping of host-owned pages.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Mapping {
    pub(crate) gpu: u64,
    pub(crate) firmware: u64,
    pub(crate) bytes: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct RenderLayout<const N: usize> {
    pub(crate) ta: Queue,
    pub(crate) fragment: Queue,
    pub(crate) uma: Uma,
    pub(crate) parameters: Parameters<N>,
    pub(crate) target: target::Layout,
    /// Carve state of the target ring.
    pub(crate) ring: Ring,
    /// Storage of the target ring. Its GPU range is twice `bytes` long: the second half maps
    /// the same pages again and has no storage of its own.
    pub(crate) ring_buffer: Placement,
    pub(crate) buffer: Placement,
    pub(crate) buffer_offsets: [u64; target::BUFFER_SEGMENTS],
    /// Bytes of `buffer` the target uses.
    pub(crate) buffer_bytes: u64,
    heap: u64,
}

fn aligned(range: &Range<u64>) -> bool {
    range.start % PAGE == 0 && range.end % PAGE == 0 && range.start < range.end
}

fn within(inner: &Range<u64>, outer: &Range<u64>) -> bool {
    inner.start >= outer.start && inner.end <= outer.end
}

fn intersects(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn pages(bytes: u64) -> Option<u64> {
    bytes
        .checked_next_multiple_of(PAGE)
        .filter(|&bytes| bytes != 0)
}

fn extent(start: u64, bytes: u64, alignment: u64) -> Option<Range<u64>> {
    let end = start.checked_add(bytes)?;
    (bytes != 0 && start % alignment == 0).then_some(start..end)
}

struct Cursor(Range<u64>);

impl Cursor {
    fn take(&mut self, bytes: u64) -> Option<u64> {
        let start = self.0.start;
        let end = start.checked_add(bytes)?;
        if end > self.0.end {
            return None;
        }
        self.0.start = end;
        Some(start)
    }
}

impl Queue {
    fn extents(&self, window: &Range<u64>) -> Option<(Range<u64>, Range<u64>)> {
        let placement = self.hardware_queue;
        let firmware = extent(placement.firmware, placement.bytes, 1)?;
        let gpu = extent(placement.gpu?, placement.bytes, 1)?;
        (!intersects(&firmware, window)).then_some((firmware, gpu))
    }
}

impl Uma {
    fn new(firmware: &Range<u64>, gpu: &UmaGpu, ring_bytes: u64) -> Result<Self, Error> {
        let mut cursor = Cursor(firmware.clone());
        let mut host = |bytes: u64, gpu: Option<u64>| -> Result<Placement, Error> {
            let bytes = pages(bytes).ok_or(Error::Size)?;
            Ok(Placement {
                firmware: cursor.take(bytes).ok_or(Error::Firmware)?,
                gpu,
                bytes,
            })
        };
        let pool = host(uma::POOL_BYTES as u64, None)?;
        let ring = host(ring_bytes, Some(gpu.ring))?;
        let block_table = host((uma::BLOCKS * 4) as u64, Some(gpu.block_table))?;
        let growth = host(8, None)?;
        let mut blocks = [growth; uma::BLOCKS];
        for (block, &address) in blocks.iter_mut().zip(&gpu.blocks) {
            *block = host(uma::BLOCK_BYTES, Some(address))?;
        }
        Ok(Self {
            pool,
            ring,
            block_table,
            growth,
            blocks,
        })
    }

    fn gpu_extents(&self) -> Option<[Range<u64>; 2 + uma::BLOCKS]> {
        let of =
            |placement: Placement, alignment| extent(placement.gpu?, placement.bytes, alignment);
        let mut extents = [
            of(self.ring, PAGE)?,
            of(self.block_table, PAGE)?,
            0..0,
            0..0,
            0..0,
        ];
        for (extent, &block) in extents[2..].iter_mut().zip(&self.blocks) {
            *extent = of(block, UMA_BLOCK_ALIGNMENT)?;
        }
        Some(extents)
    }
}

impl<const N: usize> RenderLayout<N> {
    pub(crate) fn new(config: &Config) -> Result<Self, Error> {
        if !aligned(&config.window) {
            return Err(Error::Window);
        }
        for range in [&config.uma_firmware, &config.firmware] {
            if !aligned(range) || !within(range, &config.window) {
                return Err(Error::Firmware);
            }
        }
        if intersects(&config.uma_firmware, &config.firmware) {
            return Err(Error::Overlap);
        }
        let heap = &config.heap;
        if !aligned(&heap.range) || heap.range.start < heap.base || !aligned(&config.user) {
            return Err(Error::Gpu);
        }
        let (ta_firmware, ta_gpu) = config.ta.extents(&config.window).ok_or(Error::Queue)?;
        let (fragment_firmware, fragment_gpu) = config
            .fragment
            .extents(&config.window)
            .ok_or(Error::Queue)?;
        if intersects(&ta_firmware, &fragment_firmware) {
            return Err(Error::Queue);
        }

        let uma = Uma::new(&config.uma_firmware, &config.uma_gpu, config.uma_ring_bytes)?;
        let [uma_ring, uma_table, block_0, block_1, block_2] =
            uma.gpu_extents().ok_or(Error::Gpu)?;
        let extents = [
            config.user.clone(),
            heap.range.clone(),
            uma_ring,
            uma_table,
            block_0,
            block_1,
            block_2,
            ta_gpu,
            fragment_gpu,
        ];
        for (index, first) in extents.iter().enumerate() {
            if extents[index + 1..]
                .iter()
                .any(|second| intersects(first, second))
            {
                return Err(Error::Overlap);
            }
        }

        let target = config.target.layout().map_err(Error::Target)?;
        let ring = Ring::new(target.ring, PAGE, config.ring_tail, true).map_err(Error::Target)?;
        let (buffer_offsets, buffer_bytes) =
            target::pack(&target.buffer, &[0; target::BUFFER_SEGMENTS - 1])
                .map_err(Error::Target)?;

        let mut firmware = Cursor(config.firmware.clone());
        let mut gpu = Cursor(heap.range.clone());
        let backing = ring.backing_bytes();
        let mapped = backing.checked_mul(2).ok_or(Error::Size)?;
        let ring_buffer = Placement {
            firmware: firmware.take(backing).ok_or(Error::Firmware)?,
            gpu: Some(gpu.take(mapped).ok_or(Error::Gpu)?),
            bytes: backing,
        };
        let bytes = pages(buffer_bytes).ok_or(Error::Size)?;
        let buffer = Placement {
            firmware: firmware.take(bytes).ok_or(Error::Firmware)?,
            gpu: Some(gpu.take(bytes).ok_or(Error::Gpu)?),
            bytes,
        };
        if firmware.0.is_empty() {
            return Err(Error::Firmware);
        }
        if gpu.0.is_empty() {
            return Err(Error::Gpu);
        }
        let parameters = Parameters::new(firmware.0, gpu.0, heap.base, config.parameters)
            .ok_or(Error::Parameters)?;
        Ok(Self {
            ta: config.ta,
            fragment: config.fragment,
            uma,
            parameters,
            target,
            ring,
            ring_buffer,
            buffer,
            buffer_offsets,
            buffer_bytes,
            heap: heap.base,
        })
    }

    /// Constructs the render layout directly on the heap to avoid large kernel stack frames.
    #[cfg(not(test))]
    #[inline(never)]
    pub(crate) fn new_boxed(
        config: &Config,
    ) -> Result<kernel::alloc::KBox<Self>, kernel::error::Error> {
        use kernel::prelude::*;

        if !aligned(&config.window) {
            return Err(EINVAL);
        }
        for range in [&config.uma_firmware, &config.firmware] {
            if !aligned(range) || !within(range, &config.window) {
                return Err(EINVAL);
            }
        }
        if intersects(&config.uma_firmware, &config.firmware) {
            return Err(EINVAL);
        }
        let heap = &config.heap;
        if !aligned(&heap.range) || heap.range.start < heap.base || !aligned(&config.user) {
            return Err(EINVAL);
        }
        let (ta_firmware, ta_gpu) = config.ta.extents(&config.window).ok_or(EINVAL)?;
        let (fragment_firmware, fragment_gpu) =
            config.fragment.extents(&config.window).ok_or(EINVAL)?;
        if intersects(&ta_firmware, &fragment_firmware) {
            return Err(EINVAL);
        }

        let uma = Uma::new(&config.uma_firmware, &config.uma_gpu, config.uma_ring_bytes)
            .map_err(|_| EINVAL)?;
        let [uma_ring, uma_table, block_0, block_1, block_2] =
            uma.gpu_extents().ok_or(EINVAL)?;
        let extents = [
            config.user.clone(),
            heap.range.clone(),
            uma_ring,
            uma_table,
            block_0,
            block_1,
            block_2,
            ta_gpu,
            fragment_gpu,
        ];
        for (index, first) in extents.iter().enumerate() {
            if extents[index + 1..]
                .iter()
                .any(|second| intersects(first, second))
            {
                return Err(EINVAL);
            }
        }

        let target = config.target.layout().map_err(|_| EINVAL)?;
        let ring = Ring::new(target.ring, PAGE, config.ring_tail, true).map_err(|_| EINVAL)?;
        let (buffer_offsets, buffer_bytes) =
            target::pack(&target.buffer, &[0; target::BUFFER_SEGMENTS - 1])
                .map_err(|_| EINVAL)?;

        let mut firmware = Cursor(config.firmware.clone());
        let mut gpu = Cursor(heap.range.clone());
        let backing = ring.backing_bytes();
        let mapped = backing.checked_mul(2).ok_or(EINVAL)?;
        let ring_buffer = Placement {
            firmware: firmware.take(backing).ok_or(EINVAL)?,
            gpu: Some(gpu.take(mapped).ok_or(EINVAL)?),
            bytes: backing,
        };
        let bytes = pages(buffer_bytes).ok_or(EINVAL)?;
        let buffer = Placement {
            firmware: firmware.take(bytes).ok_or(EINVAL)?,
            gpu: Some(gpu.take(bytes).ok_or(EINVAL)?),
            bytes,
        };
        if firmware.0.is_empty() || gpu.0.is_empty() {
            return Err(EINVAL);
        }
        let parameters =
            Parameters::new(firmware.0, gpu.0, heap.base, config.parameters).ok_or(EINVAL)?;
        Ok(KBox::init(
            init!(Self {
                ta: config.ta,
                fragment: config.fragment,
                uma,
                parameters,
                target,
                ring,
                ring_buffer,
                buffer,
                buffer_offsets,
                buffer_bytes,
                heap: heap.base,
            }),
            GFP_KERNEL,
        )?)
    }

    pub(crate) fn heap(&self) -> u64 {
        self.heap
    }

    /// Full GPU address of the target ring.
    pub(crate) fn ring_gpu(&self) -> u64 {
        self.ring_buffer.gpu.unwrap()
    }

    /// Heap-relative offset of the target ring.
    pub(crate) fn ring_heap(&self) -> u64 {
        self.ring_gpu() - self.heap
    }

    /// Full GPU address of the target buffer.
    pub(crate) fn buffer_gpu(&self) -> u64 {
        self.buffer.gpu.unwrap()
    }

    /// Heap-relative offset of the target buffer.
    pub(crate) fn buffer_heap(&self) -> u64 {
        self.buffer_gpu() - self.heap
    }

    /// The two GPU mappings of the target ring's pages.
    pub(crate) fn ring_mappings(&self) -> [Mapping; 2] {
        let mapping = |offset| Mapping {
            gpu: self.ring_gpu() + offset,
            firmware: self.ring_buffer.firmware,
            bytes: self.ring_buffer.bytes,
        };
        [mapping(0), mapping(self.ring.mirror_offset())]
    }

    /// GPU range the target ring occupies, mirror included.
    pub(crate) fn ring_gpu_range(&self) -> Range<u64> {
        self.ring_gpu()..self.ring_gpu() + 2 * self.ring_buffer.bytes
    }
}
