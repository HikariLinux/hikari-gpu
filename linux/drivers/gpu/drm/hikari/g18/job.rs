// SPDX-License-Identifier: MIT

//! What the jobs of the host's one queue share, built before anything runs: the queue and its
//! hardware queue as objects of the kernel allocators, and the buffers of the context the
//! jobs run in, in pages of the host window.
//!
//! The program itself (shader, load sequence, bindings, initial output) is opaque input that
//! the bootloader staged in the image; the host copies it into pages of its own.

use core::ops::Range;

use kernel::{
    device::{
        property::FwNode,
        Bound,
        Device, //
    },
    dma_fence::producer::FenceContext,
    io::PhysAddr,
    prelude::*,
    sync::Arc, //
};

use crate::{
    alloc::Allocator,
    driver::AsahiDevice,
    event::EventManager,
    fw::channels::PipeType,
    fw::g18::{
        compute::{
            self,
            ChannelSizes, //
        },
        dm,
        ksm,
        uma,
        EncodeError, //
    },
    fw::types::{
        GpuArray,
        GpuObject, //
    },
    gpu,
    pgtable::{
        prot::{Prot, PROT_GPU_FW_SHARED_RW, PROT_GPU_RO_FW_SHARED_RW},
        UAT_PGSZ, //
    },
    workqueue,
};

use super::{
    commands::Census,
    context::GpuContext,
    flight::Done,
    kspace::SchedulerSpace,
    layout::{
        JobLayout,
        Placement,
        PAGE, //
    },
    memory::FirmwareImage,
    program::{
        self,
        OUTPUT_WORDS, //
    },
    queue::{
        self,
        Backend, //
    },
    window::{
        HostPage,
        HostWindow, //
    },
};

const _: () = assert!(PAGE == UAT_PGSZ as u64);

const HARDWARE_QUEUE_BYTES: usize = ksm::QUEUE_ENTRIES * ksm::ENTRY_BYTES;
/// Jobs that fit in the queue's ring together: two entries each, and one entry stays free.
const MAX_DEPTH: u32 = (dm::RING_CAPACITY - 1) / 2;

/// Bytes to put at an offset of a new buffer.
type Contents<'a> = &'a [(usize, &'a [u8])];

pub(super) fn encoded(result: core::result::Result<(), EncodeError>) -> Result {
    result.map_err(|_| EINVAL)
}

pub(super) fn words(read: impl Fn(usize) -> Result<u32>) -> Result<[u32; OUTPUT_WORDS]> {
    let mut words = [0; OUTPUT_WORDS];
    for (index, word) in words.iter_mut().enumerate() {
        *word = read(index * 4)?;
    }
    Ok(words)
}

/// Reads `<address offset length>` triples of a property.
fn triples(dev: &Device<Bound>, node: &FwNode, name: &CStr) -> Result<KVec<u64>> {
    let count = node.property_count_elem::<u64>(name)?;
    if count == 0 || count % 3 != 0 {
        return Err(EINVAL);
    }
    node.property_read_array_vec(name, count)?.required_by(dev)
}

/// Allocates the pages of one buffer, fills them and maps them: at the next addresses of the
/// host window, which must be `placement.firmware`, and at `placement.gpu` in `context`.
///
/// Returns the first page.
pub(super) fn back(
    window: &mut HostWindow,
    context: &mut GpuContext,
    placement: Placement,
    contents: Contents<'_>,
    source: impl FnMut(usize, &mut [u8; 8]) -> Result<bool>,
) -> Result<HostPage> {
    back_mirrored(window, context, placement, None, contents, source)
}

pub(super) fn back_prot(
    window: &mut HostWindow,
    context: &mut GpuContext,
    placement: Placement,
    gpu_prot: Prot,
    contents: Contents<'_>,
    source: impl FnMut(usize, &mut [u8; 8]) -> Result<bool>,
) -> Result<HostPage> {
    back_mirrored_recorded_prot(
        window,
        context,
        placement,
        None,
        gpu_prot,
        contents,
        source,
        |_, _| Ok(()),
    )
}

pub(super) fn back_mirrored(
    window: &mut HostWindow,
    context: &mut GpuContext,
    placement: Placement,
    mirror: Option<u64>,
    contents: Contents<'_>,
    source: impl FnMut(usize, &mut [u8; 8]) -> Result<bool>,
) -> Result<HostPage> {
    back_mirrored_recorded(window, context, placement, mirror, contents, source, |_, _| {
        Ok(())
    })
}

pub(super) fn back_mirrored_recorded(
    window: &mut HostWindow,
    context: &mut GpuContext,
    placement: Placement,
    mirror: Option<u64>,
    contents: Contents<'_>,
    source: impl FnMut(usize, &mut [u8; 8]) -> Result<bool>,
    record: impl FnMut(Range<u64>, PhysAddr) -> Result,
) -> Result<HostPage> {
    back_mirrored_recorded_prot(
        window,
        context,
        placement,
        mirror,
        PROT_GPU_FW_SHARED_RW,
        contents,
        source,
        record,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn back_mirrored_recorded_prot(
    window: &mut HostWindow,
    context: &mut GpuContext,
    placement: Placement,
    mirror: Option<u64>,
    gpu_prot: Prot,
    contents: Contents<'_>,
    mut source: impl FnMut(usize, &mut [u8; 8]) -> Result<bool>,
    mut record: impl FnMut(Range<u64>, PhysAddr) -> Result,
) -> Result<HostPage> {
    let firmware = window.next_va()..window.end_va();
    if placement.firmware != firmware.start
        || !placement.fits(&firmware)
        || mirror.is_some_and(|gpu| gpu % PAGE != 0 || gpu.checked_add(placement.bytes).is_none())
        || !contents
            .iter()
            .all(|&(offset, data)| placement.holds(offset, data.len()))
    {
        return Err(EINVAL);
    }
    let mut first = None;
    for index in 0..usize::try_from(placement.bytes / PAGE)? {
        let (start, end) = (index * UAT_PGSZ, (index + 1) * UAT_PGSZ);
        let page = window.alloc_page()?;
        for &(offset, data) in contents {
            let from = start.max(offset);
            let to = end.min(offset + data.len());
            if from < to {
                window.write(&page, from - start, &data[from - offset..to - offset])?;
            }
        }
        let mut word = [0; 8];
        for at in (0..UAT_PGSZ).step_by(8) {
            if !source(start + at, &mut word)? {
                break;
            }
            window.write(&page, at, &word)?;
        }
        let mapped = window.map_next(page, PROT_GPU_RO_FW_SHARED_RW)?;
        for gpu in [placement.gpu, mirror].into_iter().flatten() {
            let va = gpu + start as u64;
            let phys = window.physical(mapped)?;
            // SAFETY: The page belongs to the host window. `Runtime` drops the context before
            // the window, and retains both if the GPU may still run.
            unsafe { context.map_prot(va..va + PAGE, phys, gpu_prot) }?;
            record(va..va + PAGE, phys)?;
        }
        first.get_or_insert(mapped);
    }
    first.ok_or(EINVAL)
}

/// The first `N` bytes of the scratch buffer.
fn array<const N: usize>(scratch: &mut [u8]) -> Result<&mut [u8; N]> {
    scratch
        .get_mut(..N)
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or(EINVAL)
}

/// No bytes beyond the listed contents.
fn nothing(_: usize, _: &mut [u8; 8]) -> Result<bool> {
    Ok(false)
}

/// The load sequence and the table of bindings of the staged program, which a job that
/// writes to an output of its own gets copies of.
pub(super) struct Fixture {
    pub(super) load: [u8; program::LOAD_BYTES],
    pub(super) bindings: [u8; program::BINDINGS_BYTES],
}

/// Jobs to run after the single ones: how many, and how many of them at a time.
#[derive(Debug, Copy, Clone)]
pub(super) struct Phase {
    pub(super) jobs: u32,
    pub(super) depth: u32,
}

/// The queue, what its jobs share and what to expect of them.
pub(super) struct OwnedJob {
    pub(super) layout: KBox<JobLayout>,
    /// GPU context the jobs run in.
    pub(super) slot: u32,
    pub(super) queue: Arc<workqueue::Queue<Backend>>,
    pub(super) ring: Arc<GpuObject<queue::Ring>>,
    pub(super) hardware_queue: GpuArray<u8>,
    pub(super) fences: FenceContext,
    /// The queue's configuration command, until it was seen retired.
    pub(super) config: Option<Arc<Done>>,
    pub(super) census: Census,
    /// Number of jobs started, which is the timestamp of the last.
    pub(super) started: u64,
    /// Firmware address of every work command built so far.
    pub(super) work_seen: KVec<u64>,
    pub(super) fixture: KBox<Fixture>,
    pub(super) phases: KVec<Phase>,
    /// GPU address of the staged program's output, and the page currently mapped there.
    pub(super) output_va: u64,
    pub(super) output: HostPage,
    /// Initial and expected output words of each job after the first that runs the staged
    /// program as it is.
    pub(super) further: KVec<[u32; 2 * OUTPUT_WORDS]>,
    /// Leave out the invalidation when a job's output page replaces the previous one.
    pub(super) skip_gpu_tlbi: bool,
    /// Offset of the output words in their page.
    pub(super) output_offset: usize,
    /// Where the bootloader put the output in the image. No job may write there.
    pub(super) staged_output: usize,
    pub(super) staged_words: [u32; OUTPUT_WORDS],
    pub(super) expected: [u32; OUTPUT_WORDS],
}

/// What [`OwnedJob::bind()`] builds the queue from.
pub(super) struct Setup<'a, 'b> {
    pub(super) drm: &'a AsahiDevice,
    pub(super) manager: Arc<EventManager>,
    pub(super) alloc: &'a mut gpu::BoundKernelAllocators<'b>,
    pub(super) scheduler: &'a mut SchedulerSpace,
    /// GPU context the jobs run in.
    pub(super) slot: u32,
    pub(super) completion: compute::Completion,
    /// The slot of the context that is shared with context 0.
    pub(super) gpu_window: Range<u64>,
}

impl OwnedJob {
    /// Builds the queue and what its jobs share for GPU context `setup.slot`. Nothing can
    /// run yet: the context is not published.
    pub(super) fn bind(
        dev: &Device<Bound>,
        node: &FwNode,
        image: &FirmwareImage,
        window: &mut HostWindow,
        context: &mut GpuContext,
        setup: Setup<'_, '_>,
    ) -> Result<Self> {
        let Setup {
            drm,
            manager,
            alloc,
            scheduler,
            slot,
            completion,
            gpu_window: gpu,
        } = setup;
        let output_va: u64 = node
            .property_read(c"hikari,output-gpu-va")
            .required_by(dev)?;
        let program_va: u64 = node
            .property_read(c"hikari,program-gpu-va")
            .required_by(dev)?;
        let staged_output: u32 = node
            .property_read(c"hikari,output-offset")
            .required_by(dev)?;
        let staged_output = image.slice(staged_output.into(), OUTPUT_WORDS * 4, 4)?;
        let expected: KVec<u32> = node
            .property_read_array_vec(c"hikari,expected-output", OUTPUT_WORDS)?
            .required_by(dev)?;
        let expected = [expected[0], expected[1], expected[2], expected[3]];
        let staged_words = words(|at| image.read32(staged_output + at))?;
        if staged_words[0] == expected[0] || staged_words[1..] != expected[1..] {
            dev_err!(dev, "Output must differ from the result in word 0 only\n");
            return Err(EINVAL);
        }

        let core_config: u32 = node
            .property_read(c"hikari,gpu-core-config")
            .required_by(dev)?;
        let sizes = ChannelSizes::from_core_config(core_config).ok_or_else(|| {
            dev_err!(dev, "Unusable GPU core configuration {:#x}\n", core_config);
            EINVAL
        })?;

        let ring = queue::new(alloc, completion.list)?;
        let memory = alloc
            .gpu
            .alloc_generic::<u8>(HARDWARE_QUEUE_BYTES, UAT_PGSZ, None)?;
        let hardware_queue = GpuArray::empty(memory, HARDWARE_QUEUE_BYTES)?;
        // SAFETY: `Runtime::run()` tells the scheduler space that the cluster is powered
        // before it powers it on. The space is a field of the runtime, as the context is, and
        // the runtime alone powers the cluster.
        unsafe { scheduler.sync(context) }?;
        let firmware = hardware_queue.gpu_va().get();
        let placed = Placement {
            firmware,
            gpu: Some(scheduler.gpu_address(firmware, HARDWARE_QUEUE_BYTES)?),
            bytes: HARDWARE_QUEUE_BYTES as u64,
        };
        let buffers = window.next_va()..window.end_va();
        let jobs = gpu.start..scheduler.gpu_range().start;
        let layout = Self::layout(
            dev,
            buffers,
            jobs,
            sizes,
            completion,
            (ring.gpu_va().get(), placed),
        )?;

        let further = Self::further_jobs(dev, node)?;
        let phases = Self::phases(dev, node)?;
        Self::back_encoded(window, context, &layout, program_va)?;
        let fixtures = triples(dev, node, c"hikari,gpu-fixtures")?;
        let output =
            Self::back_program(image, window, context, &fixtures, output_va, staged_output)
                .inspect_err(|_| {
                    dev_err!(dev, "Output is not the single page at its GPU address\n")
                })?;
        let fixture = Self::fixture(image, &fixtures, program_va, output_va).inspect_err(|_| {
            dev_err!(
                dev,
                "Staged program does not name its bindings and output as expected\n"
            )
        })?;
        Self::map_staged(dev, node, image, context)?;
        // SAFETY: Context 0's tables lie in the reserved image, which the bootloader built and
        // nothing else writes. The cluster is off until `Runtime::run()`. The window holds only
        // the host's own scheduler objects.
        unsafe { context.share_with_context0(gpu) }.inspect_err(|_| {
            dev_err!(
                dev,
                "GPU window must be one 32 MiB slot that context 0 leaves empty\n"
            );
        })?;

        let queue = workqueue::Queue::with_backend(
            drm,
            manager,
            Backend::new(ring.clone()),
            PipeType::Compute,
            program::PRIORITY.into(),
            dm::RING_CAPACITY,
        )?;
        dev_info!(
            dev,
            "g18: job built: queue {:#x}, hardware queue {:#x}/{:#x}, core config {:#x}, \
             firmware window used to {:#x}\n",
            layout.queue,
            placed.firmware,
            placed.gpu.ok_or(EINVAL)?,
            core_config,
            window.next_va()
        );
        Ok(Self {
            layout,
            slot,
            queue,
            ring,
            hardware_queue,
            fences: FenceContext::new(),
            config: None,
            census: Census::new()?,
            started: 0,
            work_seen: KVec::new(),
            fixture,
            phases,
            output_va,
            output,
            further,
            skip_gpu_tlbi: node.property_read_bool(c"hikari,skip-gpu-tlbi"),
            output_offset: staged_output % UAT_PGSZ,
            staged_output,
            staged_words,
            expected,
        })
    }

    /// Reads the initial and expected output words of the jobs after the first that run the
    /// staged program as it is, if any.
    fn further_jobs(dev: &Device<Bound>, node: &FwNode) -> Result<KVec<[u32; 2 * OUTPUT_WORDS]>> {
        let mut jobs = KVec::new();
        if !node.property_present(c"hikari,job-outputs") {
            return Ok(jobs);
        }
        let count = node.property_count_elem::<u32>(c"hikari,job-outputs")?;
        let words: KVec<u32> = node
            .property_read_array_vec(c"hikari,job-outputs", count)?
            .required_by(dev)?;
        if count % (2 * OUTPUT_WORDS) != 0 {
            dev_err!(dev, "Unusable list of further jobs\n");
            return Err(EINVAL);
        }
        for job in words.chunks_exact(2 * OUTPUT_WORDS) {
            let (initial, expected) = job.split_at(OUTPUT_WORDS);
            if initial[0] == expected[0] || initial[1..] != expected[1..] {
                dev_err!(dev, "Output must differ from the result in word 0 only\n");
                return Err(EINVAL);
            }
            let mut entry = [0; 2 * OUTPUT_WORDS];
            entry.copy_from_slice(job);
            jobs.push(entry, GFP_KERNEL)?;
        }
        Ok(jobs)
    }

    /// Reads the `<jobs depth>` pairs of the phases to run after the single jobs, if any.
    fn phases(dev: &Device<Bound>, node: &FwNode) -> Result<KVec<Phase>> {
        let mut phases = KVec::new();
        if !node.property_present(c"hikari,queue-test") {
            return Ok(phases);
        }
        let count = node.property_count_elem::<u32>(c"hikari,queue-test")?;
        let pairs: KVec<u32> = node
            .property_read_array_vec(c"hikari,queue-test", count)?
            .required_by(dev)?;
        let usable = |pair: &[u32]| pair[0] != 0 && (1..=MAX_DEPTH).contains(&pair[1]);
        if count % 2 != 0 || !pairs.chunks_exact(2).all(usable) {
            dev_err!(dev, "Unusable list of queue test phases\n");
            return Err(EINVAL);
        }
        for pair in pairs.chunks_exact(2) {
            let phase = Phase {
                jobs: pair[0],
                depth: pair[1],
            };
            phases.push(phase, GFP_KERNEL)?;
        }
        Ok(phases)
    }

    /// Places the buffers the jobs share. The layout goes on the heap, out of line, so that
    /// neither it nor its temporaries sit in the frame of [`Self::bind()`].
    #[inline(never)]
    fn layout(
        dev: &Device<Bound>,
        firmware: Range<u64>,
        gpu: Range<u64>,
        sizes: ChannelSizes,
        completion: compute::Completion,
        (queue, hardware_queue): (u64, Placement),
    ) -> Result<KBox<JobLayout>> {
        let layout = JobLayout::new(firmware, gpu, sizes, completion, queue, hardware_queue);
        let Some(layout) = layout else {
            dev_err!(dev, "Host window or GPU window too small for the job\n");
            return Err(ENOMEM);
        };
        Ok(KBox::new(layout, GFP_KERNEL)?)
    }

    /// Backs every buffer of `layout`, with what the host encodes in it.
    fn back_encoded(
        window: &mut HostWindow,
        context: &mut GpuContext,
        layout: &JobLayout,
        program_va: u64,
    ) -> Result {
        // One heap buffer for every encoding: this function calls deep into the page allocator
        // once per page, so nothing large may live in its frame.
        let mut scratch = KVec::from_elem(0u8, uma::POOL_BYTES, GFP_KERNEL)?;

        back(window, context, layout.channel, &[], nothing)?;
        let buffer = array::<{ compute::DISPATCH_BYTES }>(&mut scratch)?;
        encoded(JobLayout::encode_stream(buffer, program_va))?;
        back(window, context, layout.stream, &[(0, &buffer[..])], nothing)?;
        back(window, context, layout.preempt, &[], nothing)?;

        let buffer = array::<{ uma::POOL_BYTES }>(&mut scratch)?;
        encoded(layout.encode_pool(buffer))?;
        back(window, context, layout.pool, &[(0, &buffer[..])], nothing)?;
        back(window, context, layout.ring, &[], nothing)?;
        let buffer = array::<{ uma::BLOCKS * 4 }>(&mut scratch)?;
        encoded(layout.encode_block_table(buffer))?;
        back(
            window,
            context,
            layout.block_table,
            &[(0, &buffer[..])],
            nothing,
        )?;
        back(window, context, layout.growth, &[], nothing)?;
        for block in layout.blocks {
            back(window, context, block, &[], nothing)?;
        }
        Ok(())
    }

    /// Copies the opaque parts of the program from the image into pages of the host and maps
    /// them at their GPU addresses. Returns the page of the output, which must be the copy of
    /// the image page that holds `staged_output`.
    fn back_program(
        image: &FirmwareImage,
        window: &mut HostWindow,
        context: &mut GpuContext,
        fixtures: &[u64],
        output_va: u64,
        staged_output: usize,
    ) -> Result<HostPage> {
        let mut output = None;
        for fixture in fixtures.chunks_exact(3) {
            let bytes = usize::try_from(fixture[2])?;
            let source = image.slice(fixture[1], bytes, UAT_PGSZ)?;
            if bytes == 0 || bytes % UAT_PGSZ != 0 {
                return Err(EINVAL);
            }
            let placement = Placement {
                firmware: window.next_va(),
                gpu: Some(fixture[0]),
                bytes: fixture[2],
            };
            let first = back(window, context, placement, &[], |at, word| {
                *word = image.read64(source + at)?.to_ne_bytes();
                Ok(true)
            })?;
            if fixture[0] == output_va {
                if bytes != UAT_PGSZ || staged_output - staged_output % UAT_PGSZ != source {
                    return Err(EINVAL);
                }
                output = Some(first);
            }
        }
        output.ok_or(EINVAL)
    }

    /// Reads `N` bytes that a fixture holds at GPU address `va` from the image.
    fn staged<const N: usize>(image: &FirmwareImage, fixtures: &[u64], va: u64) -> Result<[u8; N]> {
        let holds = |fixture: &&[u64]| {
            fixture[0] <= va && va - fixture[0] <= fixture[2].saturating_sub(N as u64)
        };
        let fixture = fixtures.chunks_exact(3).find(holds).ok_or(EINVAL)?;
        let source = image.slice(fixture[1] + (va - fixture[0]), N, 4)?;
        let mut bytes = [0; N];
        for (index, word) in bytes.chunks_exact_mut(4).enumerate() {
            word.copy_from_slice(&image.read32(source + index * 4)?.to_le_bytes());
        }
        Ok(bytes)
    }

    /// Reads the parts of the staged program that a job with an output of its own replaces,
    /// and checks that they lead from the program to the staged output.
    #[inline(never)]
    fn fixture(
        image: &FirmwareImage,
        fixtures: &[u64],
        program_va: u64,
        output_va: u64,
    ) -> Result<KBox<Fixture>> {
        let load = Self::staged(image, fixtures, program_va)?;
        let bindings_va = program::bindings_address(&load).ok_or(EINVAL)?;
        let bindings: [u8; program::BINDINGS_BYTES] = Self::staged(image, fixtures, bindings_va)?;
        let mut output = [0; 8];
        output.copy_from_slice(&bindings[program::BINDINGS_OUTPUT..][..8]);
        if u64::from_le_bytes(output) != output_va {
            return Err(EINVAL);
        }
        Ok(KBox::new(Fixture { load, bindings }, GFP_KERNEL)?)
    }

    /// Maps what the job uses but the image still owns: memory that the firmware's own
    /// initialization data names.
    pub(super) fn map_staged(
        dev: &Device<Bound>,
        node: &FwNode,
        image: &FirmwareImage,
        context: &mut GpuContext,
    ) -> Result {
        Self::map_staged_recorded(dev, node, image, context, |_, _| Ok(()))
    }

    pub(super) fn map_staged_recorded(
        dev: &Device<Bound>,
        node: &FwNode,
        image: &FirmwareImage,
        context: &mut GpuContext,
        mut record: impl FnMut(Range<u64>, PhysAddr) -> Result,
    ) -> Result {
        for map in triples(dev, node, c"hikari,gpu-maps")?.chunks_exact(3) {
            let range: Range<u64> = map[0]..map[0].checked_add(map[2]).ok_or(EINVAL)?;
            let source = image.slice(map[1], usize::try_from(map[2])?, UAT_PGSZ)?;
            let phys = image.phys(source);
            // SAFETY: The range lies in the reserved image, which is never freed and which the
            // bootloader filled for the GPU to use.
            unsafe { context.map(range.clone(), phys) }?;
            record(range, phys)?;
        }
        Ok(())
    }
}
