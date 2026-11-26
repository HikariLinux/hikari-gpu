// SPDX-License-Identifier: MIT

//! Commands of a firmware queue as objects of the shared framework, which keeps each until
//! the firmware reported the job it belongs to.
//!
//! What a command holds is encoded by `fw::g18`; here it is only bytes with an owner.

use core::mem::MaybeUninit;
use core::sync::atomic::{
    AtomicU32,
    Ordering::{
        AcqRel,
        Acquire, //
    }, //
};

use kernel::{
    prelude::*,
    sync::Arc, //
};

use crate::{
    alloc::{
        Allocation,
        Allocator,
        BoundAllocator,
        DefaultAllocator, //
    },
    fw::{
        g18::{
            compute,
            ksm, //
        },
        types::GpuObject,
        workqueue::Command, //
    },
    object::GpuStruct,
};

use super::flight::Instance;

/// Counts the command objects that exist.
#[derive(Clone)]
pub(super) struct Census(Arc<AtomicU32>);

impl Census {
    pub(super) fn new() -> Result<Self> {
        Ok(Self(Arc::new(AtomicU32::new(0), GFP_KERNEL)?))
    }

    pub(super) fn count(&self) -> u32 {
        self.0.load(Acquire)
    }

    fn enter(&self) -> Counted {
        self.0.fetch_add(1, AcqRel);
        Counted(self.clone())
    }
}

/// One command object in a [`Census`]. It leaves when the object has given its memory back:
/// an object drops its allocation before what it owns.
struct Counted(Census);

impl Drop for Counted {
    fn drop(&mut self) {
        self.0 .0.fetch_sub(1, AcqRel);
    }
}

/// A command of `N` encoded bytes, which keeps `K`: what the command names and no other
/// object owns for as long.
pub(super) struct Encoded<const N: usize, K = ()> {
    _keeps: K,
    _counted: Counted,
}

impl<const N: usize, K: 'static> GpuStruct for Encoded<N, K> {
    type Raw<'a> = [u8; N];
}

impl<const N: usize, K: Send + Sync + 'static> Command for Encoded<N, K> {}

pub(super) type Config = Encoded<{ ksm::CONFIG_BYTES }>;
pub(super) type Work = Encoded<{ compute::WORK_BYTES }, Option<Arc<Instance>>>;
pub(super) type Kick = Encoded<{ ksm::KICK_BYTES }>;

impl<const N: usize, K: 'static> Encoded<N, K> {
    /// Allocates a command with alignment `align` and has `encode` fill it, given the
    /// command's address in the firmware window.
    pub(super) fn new(
        alloc: &mut BoundAllocator<'_, DefaultAllocator>,
        align: usize,
        census: &Census,
        keeps: K,
        encode: impl FnOnce(u64, &mut [u8; N]) -> Result,
    ) -> Result<GpuObject<Self>> {
        let memory = alloc.alloc_generic::<Self>(N, align, None)?;
        let va = memory.gpu_ptr();
        let inner = Self {
            _keeps: keeps,
            _counted: census.enter(),
        };
        GpuObject::new_inplace(memory, inner, |_inner, raw: &mut MaybeUninit<[u8; N]>| {
            // SAFETY: Zero is a valid value of every byte of the array.
            let bytes = unsafe {
                raw.as_mut_ptr().write_bytes(0, 1);
                raw.assume_init_mut()
            };
            encode(va, bytes)?;
            Ok(bytes)
        })
    }
}
