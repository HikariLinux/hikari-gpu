// SPDX-License-Identifier: MIT

//! G18 firmware command encoding.

pub(crate) mod compute;
pub(crate) mod dm;
pub(crate) mod event;
pub(crate) mod fragment;
pub(crate) mod ksm;
pub(crate) mod rce;
pub(crate) mod ta;
pub(crate) mod target;
pub(crate) mod uma;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum EncodeError {
    Register,
    Mode,
    EntryCount,
    Alignment,
    Address,
    Priority,
    Size,
    Index,
}

fn put<const N: usize>(output: &mut [u8], offset: usize, value: [u8; N]) {
    output[offset..offset + N].copy_from_slice(&value);
}

pub(crate) mod parameter;
pub(crate) mod render;
