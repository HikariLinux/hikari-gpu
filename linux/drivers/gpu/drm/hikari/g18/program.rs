// SPDX-License-Identifier: MIT

//! State of the one program this driver can run so far: the integer addition whose shader, load
//! sequence and bindings the bootloader supplies as opaque bytes.
//!
//! These are the values the platform's driver was observed to use for that program. A real
//! submission path gets them with the program. Nothing here describes the machine.

use crate::fw::g18::compute::ProgramState;

pub(crate) const STATE: ProgramState = ProgramState {
    rce_a5e0: 0x60010,
    rce_101d8: 0x1c,
    rce_1a0d8: 0x8,
    channel_mode: 1,
    uma_config: 0xae0000,
    pool_flag: 1,
};

pub(crate) const PIPELINE_FLAGS: u32 = 0x40;
pub(crate) const QOS: u8 = 1;
pub(crate) const PRIORITY: u8 = 2;
pub(crate) const HARDWARE_QUEUE: u16 = 0;

/// Size of the program's load sequence, which the dispatch names.
pub(crate) const LOAD_BYTES: usize = 180;
/// Size of the table of bindings that the load sequence names.
pub(crate) const BINDINGS_BYTES: usize = 32;
/// Offset in the table of bindings of the GPU address of the output.
pub(crate) const BINDINGS_OUTPUT: usize = 0;
pub(crate) const OUTPUT_WORDS: usize = 4;

/// The load sequence starts with two operations that carry the halves of the address of the
/// table of bindings. Only these twelve bytes are understood.
const LOAD_ADDRESS_LOW: (usize, [u8; 2]) = (0, [0x11, 0x05]);
const LOAD_ADDRESS_HIGH: (usize, [u8; 2]) = (6, [0x11, 0x07]);

fn names_bindings(load: &[u8; LOAD_BYTES]) -> bool {
    [LOAD_ADDRESS_LOW, LOAD_ADDRESS_HIGH]
        .iter()
        .all(|&(at, marker)| load[at..at + 2] == marker)
}

/// The GPU address of the table of bindings that `load` names, if it is this program's.
pub(crate) fn bindings_address(load: &[u8; LOAD_BYTES]) -> Option<u64> {
    let half = |at: usize| {
        let mut bytes = [0; 4];
        bytes.copy_from_slice(&load[at + 2..at + 6]);
        u64::from(u32::from_le_bytes(bytes))
    };
    names_bindings(load).then(|| half(LOAD_ADDRESS_HIGH.0) << 32 | half(LOAD_ADDRESS_LOW.0))
}

/// Makes `load` name the table of bindings at GPU address `bindings`.
pub(crate) fn set_bindings_address(load: &mut [u8; LOAD_BYTES], bindings: u64) -> Option<()> {
    if !names_bindings(load) {
        return None;
    }
    let (low, high) = (bindings as u32, (bindings >> 32) as u32);
    load[LOAD_ADDRESS_LOW.0 + 2..][..4].copy_from_slice(&low.to_le_bytes());
    load[LOAD_ADDRESS_HIGH.0 + 2..][..4].copy_from_slice(&high.to_le_bytes());
    Some(())
}

/// What the program leaves of `initial`: the sum of the second and third word in the first.
pub(crate) fn result(initial: [u32; OUTPUT_WORDS]) -> [u32; OUTPUT_WORDS] {
    [
        initial[1].wrapping_add(initial[2]),
        initial[1],
        initial[2],
        initial[3],
    ]
}

/// Initial output words for job number `job` that no other job nearby has, with a first
/// word that the program must replace.
pub(crate) fn initial(job: u64) -> [u32; OUTPUT_WORDS] {
    let job = job as u32;
    let (a, b) = (
        job.wrapping_mul(0x9e37_79b9),
        (job ^ 0x5a5a_5a5a).rotate_left(13),
    );
    [!a.wrapping_add(b), a, b, !job]
}
