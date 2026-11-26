// SPDX-License-Identifier: MIT

use super::{rce::RegisterWrite, EncodeError};

pub(crate) const RING_SEGMENTS: usize = 3;
pub(crate) const BUFFER_SEGMENTS: usize = 8;

const MAX_DIMENSION: u32 = 0x8000;
const SQRT_3_BITS: u32 = 0x3fdd_b3d9;
const SEGMENT_ALIGNMENT: u64 = 0x1000;
const THIRD_SEGMENT_BYTES: u64 = 0x200;
const LAYERED_SEGMENT_BYTES: u64 = 256;
const POINTER_MASK: u64 = !0x3f;

/// Single-sample render target description.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Target {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) layers: u32,
    pub(crate) tile_width: u32,
    pub(crate) tile_height: u32,
    pub(crate) field_76: u32,
    pub(crate) field_80: u32,
    pub(crate) cores: u32,
    pub(crate) third_segment: bool,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) ring: [u64; RING_SEGMENTS],
    pub(crate) buffer: [u64; BUFFER_SEGMENTS],
    pub(crate) field_24: u32,
    pub(crate) field_40: u32,
    pub(crate) field_176: u64,
    pub(crate) field_184: u32,
    pub(crate) field_188: u32,
    pub(crate) field_200: [u32; 2],
    pub(crate) field_240: u64,
    pub(crate) field_248: u64,
    pub(crate) field_256: u32,
    pub(crate) field_260: u32,
    pub(crate) field_264: [u32; 2],
    pub(crate) field_272: u32,
    pub(crate) field_276: u32,
    pub(crate) field_280: u32,
}

fn macro_tiles(tiles: u32) -> u32 {
    (((tiles + 3) >> 2) + 3) & !3
}

fn macro_word(value: u32) -> u32 {
    (value << 20) | (value << 11) | (value * 3)
}

fn reciprocal(dimension: u32) -> u32 {
    let significand = u64::from((SQRT_3_BITS & 0x7f_ffff) | (1 << 23));
    let divisor = u64::from(dimension);
    let mut shift = 31 - dimension.leading_zeros();
    if significand << shift < divisor << 23 {
        shift += 1;
    }
    let numerator = significand << shift;
    let mut quotient = numerator / divisor;
    let remainder = numerator % divisor;
    quotient += u64::from(remainder * 2 > divisor || remainder * 2 == divisor && quotient & 1 != 0);
    let mut exponent = (SQRT_3_BITS >> 23) - shift;
    if quotient == 1 << 24 {
        quotient >>= 1;
        exponent += 1;
    }
    (exponent << 23) | (quotient as u32 & 0x7f_ffff)
}

impl Target {
    pub(crate) fn layout(&self) -> Result<Layout, EncodeError> {
        let dimensions = 1..=MAX_DIMENSION;
        if !dimensions.contains(&self.width)
            || !dimensions.contains(&self.height)
            || self.layers == 0
            || self.cores == 0
            || ![16, 32].contains(&self.tile_width)
            || ![16, 32].contains(&self.tile_height)
        {
            return Err(EncodeError::Size);
        }
        let tiles_x = (self.width + 31) >> 5;
        let tiles_y = (self.height + 31) >> 5;
        let macro_x = macro_tiles(tiles_x);
        let macro_y = macro_tiles(tiles_y);
        let shift_x = u32::from(self.tile_width == 16);
        let shift_y = u32::from(self.tile_height == 16);
        let cells = ((macro_x * 4) << shift_x) * ((macro_y * 4) << shift_y);

        let layers = u64::from(self.layers);
        let first = layers
            .checked_mul(u64::from(cells) * 5)
            .and_then(|bytes| bytes.checked_add(SEGMENT_ALIGNMENT - 1))
            .filter(|bytes| *bytes <= u64::from(u32::MAX))
            .ok_or(EncodeError::Size)?
            & !(SEGMENT_ALIGNMENT - 1);
        let buffer = layers
            .checked_mul(u64::from(self.cores))
            .and_then(|count| count.checked_mul(u64::from(cells) << 3))
            .ok_or(EncodeError::Size)?;

        let tile_bounds = ((tiles_y - 1) << 12) | (tiles_x - 1);
        let format = u64::from(self.field_76) | (u64::from(self.field_80) << 4);
        Ok(Layout {
            ring: [
                first,
                if self.layers > 1 {
                    LAYERED_SEGMENT_BYTES
                } else {
                    0
                },
                if self.third_segment {
                    THIRD_SEGMENT_BYTES
                } else {
                    0
                },
            ],
            buffer: [buffer, 0, 0, 0, 0, 0, 0, 0],
            field_24: (cells * 5) >> 6,
            field_40: (cells >> 3) & 0x3ff_ffff,
            field_176: format,
            field_184: 1,
            field_188: ((((macro_x << shift_x).max(1)) << 16) & 0x7fd_0000)
                | ((macro_y << shift_y).max(1) & 0x7fd),
            field_200: [reciprocal(self.width), reciprocal(self.height)],
            field_240: (if self.tile_width == 32 {
                0x2000
            } else {
                0x1000
            }) | (if self.tile_height == 32 {
                0x8000
            } else {
                0x4000
            }),
            field_248: format,
            field_256: ((self.height - 1) << 16) | (self.width - 1),
            field_260: tile_bounds,
            field_264: [macro_word(macro_x), macro_word(macro_y)],
            field_272: macro_x * macro_y,
            field_276: tile_bounds,
            field_280: tiles_x * tiles_y,
        })
    }
}

/// Offsets of the eight segments of the per-target buffer and its total size.
pub(crate) fn pack(
    sizes: &[u64; BUFFER_SEGMENTS],
    alignments: &[u64; BUFFER_SEGMENTS - 1],
) -> Result<([u64; BUFFER_SEGMENTS], u64), EncodeError> {
    let mut offsets = [0; BUFFER_SEGMENTS];
    let mut end = 0u64;
    for index in 0..BUFFER_SEGMENTS {
        offsets[index] = end;
        end = end.checked_add(sizes[index]).ok_or(EncodeError::Size)?;
        let Some(&alignment) = alignments.get(index) else {
            break;
        };
        if alignment == 0 {
            continue;
        }
        if !alignment.is_power_of_two() {
            return Err(EncodeError::Alignment);
        }
        end = end.checked_add(alignment - 1).ok_or(EncodeError::Size)? & !(alignment - 1);
    }
    Ok((offsets, end))
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Carve {
    pub(crate) offsets: [u64; RING_SEGMENTS],
    pub(crate) bytes: [u64; RING_SEGMENTS],
}

impl Carve {
    /// `heap` is the heap-relative offset of the ring allocation.
    pub(crate) fn ta_registers(&self, heap: u64) -> Result<[RegisterWrite; 6], EncodeError> {
        let [first, second, third] = self.addresses(heap)?;
        let marker = if self.bytes[2] != 0 { 1 << 63 } else { 0 };
        let third = marker | (third & POINTER_MASK);
        let pair = |shadow, register, value| {
            [
                RegisterWrite {
                    register,
                    value,
                    mode: 1,
                },
                RegisterWrite {
                    register: shadow,
                    value,
                    mode: 0,
                },
            ]
        };
        let [a, b] = pair(0x1c9c8, 0x1c038, first);
        let [c, d] = pair(0x1c9c0, 0x1c030, third);
        let [e, f] = pair(0x1c9d8, 0x1c078, second);
        Ok([a, b, c, d, e, f])
    }

    /// `gpu` is the full GPU address of the ring allocation.
    pub(crate) fn fragment_registers(
        &self,
        gpu: u64,
        field_24: u32,
    ) -> Result<[RegisterWrite; 4], EncodeError> {
        let [first, second, third] = self.addresses(gpu)?;
        Ok([
            RegisterWrite {
                register: 0x16098,
                value: third & POINTER_MASK,
                mode: 0,
            },
            RegisterWrite {
                register: 0x16428,
                value: first,
                mode: 1,
            },
            RegisterWrite {
                register: 0x16060,
                value: second,
                mode: 0,
            },
            RegisterWrite {
                register: 0x16430,
                value: u64::from(field_24) << 26,
                mode: 1,
            },
        ])
    }

    fn addresses(&self, base: u64) -> Result<[u64; RING_SEGMENTS], EncodeError> {
        let mut addresses = [0; RING_SEGMENTS];
        for (address, offset) in addresses.iter_mut().zip(self.offsets) {
            *address = base.checked_add(offset).ok_or(EncodeError::Address)?;
        }
        Ok(addresses)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Ring {
    segments: [u64; RING_SEGMENTS],
    need: u64,
    capacity: u64,
    bytes: u64,
    backing_bytes: u64,
    mirrored: bool,
    head: u64,
    live: u64,
}

impl Ring {
    /// `mirrored` states that the caller maps the whole allocation a second
    /// time at `mirror_offset()`.
    pub(crate) fn new(
        segments: [u64; RING_SEGMENTS],
        page_bytes: u64,
        tail: bool,
        mirrored: bool,
    ) -> Result<Self, EncodeError> {
        if !page_bytes.is_power_of_two() {
            return Err(EncodeError::Alignment);
        }
        let need = segments
            .iter()
            .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
            .filter(|need| *need != 0)
            .ok_or(EncodeError::Size)?;
        let minimum = need.checked_mul(16).ok_or(EncodeError::Size)?;
        let mut capacity = page_bytes;
        while capacity < minimum {
            capacity = capacity.checked_mul(2).ok_or(EncodeError::Size)?;
        }
        let bytes = capacity
            .checked_add(if tail { capacity >> 4 } else { 0 })
            .ok_or(EncodeError::Size)?;
        let backing_bytes = bytes
            .checked_next_multiple_of(page_bytes)
            .filter(|bytes| bytes.checked_mul(2).is_some())
            .ok_or(EncodeError::Size)?;
        Ok(Self {
            segments,
            need,
            capacity,
            bytes,
            backing_bytes,
            mirrored,
            head: 0,
            live: 0,
        })
    }

    pub(crate) fn capacity(&self) -> u64 {
        self.capacity
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn mirror_offset(&self) -> u64 {
        self.backing_bytes
    }

    pub(crate) fn backing_bytes(&self) -> u64 {
        self.backing_bytes
    }

    pub(crate) fn head(&self) -> u64 {
        self.head
    }

    fn mapped_bytes(&self) -> u64 {
        if self.mirrored {
            self.backing_bytes * 2
        } else {
            self.backing_bytes
        }
    }

    pub(crate) fn carve(&mut self) -> Result<Carve, EncodeError> {
        Ok(self.carve_segments(self.segments)?.0)
    }

    /// Carves an arbitrary frame's ring segments (`<= self.need`) from the ring.
    pub(crate) fn carve_segments(
        &mut self,
        segments: [u64; RING_SEGMENTS],
    ) -> Result<(Carve, u64), EncodeError> {
        let need = segments
            .iter()
            .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
            .filter(|&need| need != 0 && need <= self.need)
            .ok_or(EncodeError::Size)?;
        if self.capacity - self.live < need {
            return Err(EncodeError::Index);
        }
        let mask = self.capacity - 1;
        let mut offsets = [0; RING_SEGMENTS];
        let mut cursor = self.head;
        for (offset, bytes) in offsets.iter_mut().zip(segments) {
            *offset = cursor & mask;
            if *offset + bytes > self.mapped_bytes() {
                return Err(EncodeError::Address);
            }
            cursor = cursor.wrapping_add(bytes);
        }
        self.head = cursor;
        self.live += need;
        Ok((Carve { offsets, bytes: segments }, need))
    }

    /// Retires the oldest carve once its frame has completed.
    pub(crate) fn release(&mut self) -> Result<(), EncodeError> {
        self.release_bytes(self.need)
    }

    /// Retires `bytes` carved by [`Self::carve_segments()`] once its frame has completed.
    pub(crate) fn release_bytes(&mut self, bytes: u64) -> Result<(), EncodeError> {
        self.live = self.live.checked_sub(bytes).ok_or(EncodeError::Index)?;
        Ok(())
    }
}
