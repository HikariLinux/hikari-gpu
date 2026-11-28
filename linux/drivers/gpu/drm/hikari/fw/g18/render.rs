// SPDX-License-Identifier: MIT

use super::{rce::RegisterWrite, EncodeError};

const TILE_CONTROL_BOUNDS: u64 = (0x3ff << 42) | (0x3ff << 52);

pub(crate) const MAX_DIMENSION: u32 = 4096;

pub(crate) struct Geometry {
    width: u32,
    height: u32,
}

impl Geometry {
    pub(crate) fn new(width: u32, height: u32) -> Result<Self, EncodeError> {
        if !(1..=MAX_DIMENSION).contains(&width) || !(1..=MAX_DIMENSION).contains(&height) {
            return Err(EncodeError::Size);
        }
        Ok(Self { width, height })
    }

    fn tiles(&self) -> (u64, u64) {
        (
            u64::from((self.width - 1) / 32),
            u64::from((self.height - 1) / 32),
        )
    }

    fn tile_bounds(&self) -> u64 {
        let (x, y) = self.tiles();
        (y << 12) | x
    }

    pub(crate) fn ta_registers(&self) -> [RegisterWrite; 3] {
        [
            RegisterWrite {
                register: 0x10128,
                value: (u64::from(self.height - 1) << 16) | u64::from(self.width - 1),
                mode: 1,
            },
            RegisterWrite {
                register: 0x101b8,
                value: self.tile_bounds(),
                mode: 1,
            },
            RegisterWrite {
                register: 0x1ca50,
                value: self.tile_bounds(),
                mode: 0,
            },
        ]
    }

    pub(crate) fn fragment_registers(&self, tile_control: u64) -> [RegisterWrite; 3] {
        let (x, y) = self.tiles();
        [
            RegisterWrite {
                register: 0x16470,
                value: self.tile_bounds(),
                mode: 1,
            },
            RegisterWrite {
                register: 0x15210,
                value: (u64::from(self.height) << 32) | u64::from(self.width),
                mode: 1,
            },
            RegisterWrite {
                register: 0x16068,
                value: (tile_control & !TILE_CONTROL_BOUNDS) | (x << 42) | (y << 52),
                mode: 0,
            },
        ]
    }
}
