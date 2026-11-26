// SPDX-License-Identifier: MIT

//! Input address width of a three-level UAT page table with 16K pages.

use core::ops::Range;

const PAGE_BITS: u32 = 14;
const LEVEL_BITS: u32 = PAGE_BITS - 3;

/// Number of address bits below a top-level table index.
pub(crate) const ROOT_SHIFT: u32 = PAGE_BITS + 2 * LEVEL_BITS;

/// Width in bits of the addresses one translation half covers.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct InputWidth(u32);

/// An address range relative to the start of its translation half.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Local {
    pub(crate) start: u64,
    /// At most the size of the half, so a range may end at its top.
    pub(crate) end: u64,
    /// Address bits above the width, shared by every address of the range.
    pub(crate) base: u64,
}

impl InputWidth {
    /// Width used by the existing G13/G14 backends.
    pub(crate) const LEGACY: Self = match Self::new(39) {
        Some(width) => width,
        None => panic!(),
    };

    /// Accepts widths that use a partial or full top-level table.
    pub(crate) const fn new(bits: u32) -> Option<Self> {
        if bits > ROOT_SHIFT && bits <= ROOT_SHIFT + LEVEL_BITS {
            Some(Self(bits))
        } else {
            None
        }
    }

    pub(crate) const fn bits(self) -> u32 {
        self.0
    }

    /// Size of one translation half.
    pub(crate) const fn size(self) -> u64 {
        1 << self.0
    }

    /// Strips the bits above the width from `range`.
    ///
    /// Fails unless `range` is non-empty and lies within the lower or the upper half, where those
    /// bits are all clear or all set.
    pub(crate) fn local(self, range: &Range<u64>) -> Option<Local> {
        let mask = self.size() - 1;
        let last = range.end.checked_sub(1)?;
        let base = range.start & !mask;
        if range.start > last || last & !mask != base || (base != 0 && base != !mask) {
            return None;
        }
        Some(Local {
            start: range.start & mask,
            end: (last & mask) + 1,
            base,
        })
    }

    /// Top-level table indices of the entries that translate `range`.
    pub(crate) fn root_entries(self, range: &Range<u64>) -> Option<Range<usize>> {
        let local = self.local(range)?;
        Some((local.start >> ROOT_SHIFT) as usize..((local.end - 1) >> ROOT_SHIFT) as usize + 1)
    }
}
