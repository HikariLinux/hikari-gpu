// SPDX-License-Identifier: MIT

use core::ops::Range;

use kernel::{
    device::{property::FwNode, Bound, Device},
    dma_fence::producer::FenceContext,
    io::PhysAddr,
    page::Page,
    prelude::*,
    sync::Arc,
};

use crate::{
    alloc::Allocator,
    fw::{
        channels::PipeType,
        g18::{
            compute::{self, ChannelSizes},
            dm, ksm, parameter, target, uma,
        },
        types::{GpuArray, GpuObject},
    },
    pgtable::prot::{Prot, PROT_GPU_FW_PRIV_RW, PROT_GPU_FW_SHARED_RW, PROT_GPU_SHARED_RW},
    workqueue,
};

use super::{
    commands::Census,
    context::{Gptbat, GpuContext},
    flight::Done,
    frame,
    job::{self, encoded, OwnedJob, Setup},
    layout::{Placement, PAGE},
    memory::FirmwareImage,
    notify::QueueNotifier,
    parameters::{Parameters, Sizes},
    queue::{self, Backend},
    render_input,
    render_layout::{Config, Heap, Queue, RenderLayout, UmaGpu, CODE_BASE},
    window::{HostPage, HostWindow},
    OAS,
};

pub(super) const IDS: [u16; 2] = [20, 21];
pub(super) const CLIENT_SLOTS: usize = 4;
pub(super) const CLIENT_FIRST_CONTEXT: u32 = 3;
pub(super) const CLIENT_FIRST_QUEUE: u16 = 22;
/// Decoupled Compute (CDM) hardware slot pool: 1 dedicated CDM slot on ASID 7 and KSM queue 30,
/// consuming 0 bytes in HostWindow and completely decoupled from Render slots 0..3 (ASIDs 3..6).
/// Unlimited userspace sessions multiplex over this single physical CDM pipeline via O(1)
/// GPTBAT `ttb0` fast-switching without contending with Render slots or triggering multi-queue
/// CDM firmware scheduling hazards.
pub(super) const COMPUTE_SLOTS: usize = 1;
pub(super) const COMPUTE_FIRST_CONTEXT: u32 = CLIENT_FIRST_CONTEXT + CLIENT_SLOTS as u32;
pub(super) const CLIENT_FIRST_COMPUTE_QUEUE: u16 = 30;
pub(super) const PARAMETER_ID: u32 = 10;
pub(super) const PARAMETER_SLOT: u32 = 1;
pub(super) const POOL_SLOT: u32 = 2;
pub(super) const PRIORITY: u8 = 2;

/// Reserve the first 16 MiB of CODE_BASE (0x10_0000_0000..0x10_0100_0000) for user VDM/PPP streams.
pub(super) const USER_CODE_END: u64 = CODE_BASE + 0x0100_0000;
/// Single 32 MiB L2 slot (`0x10_0200_0000..0x10_0400_0000`) holding a Render hardware slot's
/// private TA ring, target buffer, scratch, and parameter buffer.
pub(super) const SLOT_KERNEL_BASE: u64 = CODE_BASE + 0x0200_0000;
const RENDER_HEAP_END: u64 = CODE_BASE + 0x0400_0000;
/// Disjoint 32 MiB L2 slot (`0x10_0400_0000..0x10_0600_0000`) holding a Compute hardware slot's
/// private channel and preemption buffers so a single session can bind Render + Compute at once.
pub(super) const COMPUTE_SLOT_KERNEL_BASE: u64 = CODE_BASE + 0x0400_0000;
pub(super) const KERNEL_HEAP_END: u64 = CODE_BASE + 0x0600_0000;
/// Per-client kernel-owned scratch allocation (48 KiB TA scratch + 16 KiB null oclqry/dbias/scissor + 64 KiB aux_fb).
pub(super) const CLIENT_SCRATCH_BYTES: u64 = 8 * PAGE;
const L2_SLOT_BYTES: u64 = 1 << 25;

pub(super) struct RenderQueue {
    pub(super) queue: Arc<workqueue::Queue<Backend>>,
    pub(super) ring: Arc<GpuObject<queue::Ring>>,
    pub(super) hardware: GpuArray<u8>,
    pub(super) fences: FenceContext,
    pub(super) config: Option<Arc<Done>>,
}

/// Dedicated Render hardware queue pair (TA + Fragment), notifier, ring/target buffers, PB,
/// and permanent default GPU context for one Render hardware slot (`0..CLIENT_SLOTS`).
pub(super) struct ClientQueuePair {
    pub(super) context_slot: u32,
    pub(super) ids: [u16; 2],
    pub(super) queues: [RenderQueue; 2],
    pub(super) notifier: QueueNotifier,
    pub(super) hardware_gpu: [u64; 2],
    pub(super) hardware_fw: [u64; 2],
    pub(super) queue_state: GpuArray<u8>,
    pub(super) parameter_id: u32,
    pub(super) parameters: Parameters<3>,
    pub(super) pb_slots: GpuArray<u8>,
    pub(super) pb_counter: GpuArray<u8>,
    pub(super) ring: target::Ring,
    pub(super) ring_gpu: u64,
    pub(super) buffer_gpu: u64,
    /// Per-client kernel-owned zeroed 128 KiB scratch pages inside `SLOT_KERNEL_BASE` for
    /// TA/fragment context-store and optional null dbias/oclqry/scissor pointers.
    pub(super) scratch_gpu: u64,
    /// Backing pages for this slot's GPU-only mirrored TA ring, target buffer, and scratch.
    pub(super) pages: KVec<Page>,
    /// L1 table descriptor for this Render slot's private `SLOT_KERNEL_BASE` 32 MiB L2 table.
    pub(super) slot_l2_desc: u64,
    pub(super) next_ring_ticket: u64,
    pub(super) ring_leases: KVec<(u64, u64, bool)>,
    pub(super) next_timestamp: u64,
    pub(super) global_sequence: u64,
    pub(super) next_slot: u32,
    pub(super) context_generation: u64,
    pub(super) active_context: Option<GpuContext>,
}

/// Dedicated Compute (CDM) hardware slot (`0..COMPUTE_SLOTS`), decoupled from Render slots.
/// Uses pinned kernel pages (0 bytes in HostWindow) mapped at `COMPUTE_SLOT_KERNEL_BASE`.
pub(super) struct ComputeSlot {
    pub(super) context_slot: u32,
    pub(super) compute_id: u16,
    pub(super) queue: RenderQueue,
    pub(super) hw_gpu: u64,
    pub(super) hw_fw: u64,
    pub(super) queue_state: GpuArray<u8>,
    pub(super) channel_gpu: u64,
    pub(super) preempt_gpu: u64,
    pub(super) timestamp: u64,
    pub(super) pages: KVec<Page>,
    pub(super) notifier: QueueNotifier,
    /// L1 table descriptor for this Compute slot's private `COMPUTE_SLOT_KERNEL_BASE` 32 MiB L2 table.
    pub(super) slot_l2_desc: u64,
    pub(super) active_context: Option<GpuContext>,
}

pub(super) struct RenderJob {
    pub(super) layout: KBox<RenderLayout<3>>,
    pub(super) queues: [RenderQueue; 2],
    pub(super) clients: KVec<KBox<ClientQueuePair>>,
    /// Decoupled Compute hardware slots (`0..COMPUTE_SLOTS`), independent from Render slots.
    pub(super) compute_slots: KVec<KBox<ComputeSlot>>,
    /// Core channel geometry for isolated CDM compute slots (from `hikari,gpu-core-config`).
    pub(super) compute_sizes: Option<ChannelSizes>,
    /// Shared firmware/UMA 32 MiB L2 descriptors borrowed by every per-session `UserAddressSpace`.
    pub(super) shared_l2_slots: KVec<(u64, u64)>,
    pub(super) census: Census,
    pub(super) times: GpuArray<u8>,
    pub(super) queue_state: GpuArray<u8>,
    pub(super) pb_slots: GpuArray<u8>,
    pub(super) pb_counter: GpuArray<u8>,
    pub(super) output: Option<HostPage>,
    pub(super) user: Option<frame::User>,
    pub(super) gpu_window_start: u64,
    pub(super) context_generation: u64,
    pub(super) context_slot: u32,
    pub(super) started: u64,
    pub(super) next_timestamp: u64,
    pub(super) global_sequence: u64,
    pub(super) next_slot: u32,
    pub(super) next_ring_ticket: u64,
    pub(super) ring_leases: KVec<(u64, u64, bool)>,
}

fn alloc_gpu_pages(
    context: &mut GpuContext,
    gpu_va: u64,
    bytes: u64,
    prot: Prot,
    out: &mut KVec<Page>,
) -> Result {
    if (gpu_va | bytes) & (PAGE - 1) != 0 || bytes == 0 {
        return Err(EINVAL);
    }
    let count = usize::try_from(bytes / PAGE)?;
    out.reserve(count, GFP_KERNEL)?;
    for i in 0..count {
        let page = Page::alloc_page(GFP_KERNEL | __GFP_ZERO)?;
        let phys = page.phys();
        let va = gpu_va + (i as u64) * PAGE;
        // SAFETY: Pages stay owned by `ClientQueuePair::pages` / `ComputeSlot::pages` until
        // cluster power-off (or retained via `mem::forget` on fault).
        unsafe { context.map_prot(va..va + PAGE, phys, prot) }?;
        out.push(page, GFP_KERNEL)?;
    }
    Ok(())
}

fn alloc_mirrored_gpu_pages(
    context: &mut GpuContext,
    gpu_va: u64,
    mirror_va: u64,
    bytes: u64,
    prot: Prot,
    out: &mut KVec<Page>,
) -> Result {
    if (gpu_va | mirror_va | bytes) & (PAGE - 1) != 0 || bytes == 0 {
        return Err(EINVAL);
    }
    let count = usize::try_from(bytes / PAGE)?;
    out.reserve(count, GFP_KERNEL)?;
    for i in 0..count {
        let page = Page::alloc_page(GFP_KERNEL | __GFP_ZERO)?;
        let phys = page.phys();
        let off = (i as u64) * PAGE;
        // SAFETY: Pages stay owned by `ClientQueuePair::pages` until cluster power-off
        // (or retained via `mem::forget` on fault).
        unsafe {
            context.map_prot(gpu_va + off..gpu_va + off + PAGE, phys, prot)?;
            context.map_prot(mirror_va + off..mirror_va + off + PAGE, phys, prot)?;
        }
        out.push(page, GFP_KERNEL)?;
    }
    Ok(())
}

fn empty(_: usize, _: &mut [u8; 8]) -> Result<bool> {
    Ok(false)
}

fn backed_recorded(
    window: &mut HostWindow,
    context: &mut GpuContext,
    placement: Placement,
    data: &[u8],
    records: &mut KVec<(Range<u64>, PhysAddr)>,
) -> Result<HostPage> {
    job::back_mirrored_recorded(
        window,
        context,
        placement,
        None,
        &[(0, data)],
        empty,
        |range, phys| {
            records.push((range, phys), GFP_KERNEL)?;
            Ok(())
        },
    )
}

fn alloc_pb_arrays(
    alloc: &mut crate::gpu::BoundKernelAllocators<'_>,
    parameters: &mut Parameters<3>,
) -> Result<(GpuArray<u8>, GpuArray<u8>)> {
    let slots_bytes = parameters.slots.bytes as usize;
    let pb_slots_mem = alloc
        .shared
        .alloc_generic::<u8>(slots_bytes, PAGE as usize, None)?;
    let mut pb_slots = GpuArray::empty(pb_slots_mem, slots_bytes)?;
    let pb_counter_mem = alloc
        .shared
        .alloc_generic::<u8>(PAGE as usize, PAGE as usize, None)?;
    let mut pb_counter = GpuArray::empty(pb_counter_mem, PAGE as usize)?;
    pb_counter.as_mut_slice().fill(0);
    pb_counter.as_mut_slice()[..4].copy_from_slice(&1u32.to_le_bytes());
    parameters.slots.firmware = pb_slots.gpu_va().get();
    parameters.counter.firmware = pb_counter.gpu_va().get();
    encoded(parameters.encode_slots(pb_slots.as_mut_slice(), PARAMETER_SLOT, 1))?;
    Ok((pb_slots, pb_counter))
}

fn alloc_queue_state(alloc: &mut crate::gpu::BoundKernelAllocators<'_>) -> Result<GpuArray<u8>> {
    let memory = alloc.shared.alloc_generic::<u8>(64, 64, None)?;
    let mut queue_state = GpuArray::empty(memory, 64)?;
    let state = queue_state.as_mut_slice();
    state.fill(0);
    state[0] = 0xff;
    state[1] = 0xff;
    state[5] = 1;
    state[38] = 2;
    state[51] = 0xff;
    Ok(queue_state)
}

#[inline(never)]
fn build_layout(
    dev: &Device<Bound>,
    window: &HostWindow,
    gpu_window: &Range<u64>,
    scheduler: &super::kspace::SchedulerSpace,
    completion: compute::Completion,
    queues: &[RenderQueue; 2],
    pb_sizes: Sizes,
) -> Result<KBox<RenderLayout<3>>> {
    let describe = |queue: &RenderQueue| -> Result<Queue> {
        let firmware = queue.hardware.gpu_va().get();
        let bytes = ksm::QUEUE_ENTRIES * ksm::ENTRY_BYTES;
        Ok(Queue {
            queue: queue.ring.gpu_va().get(),
            completion,
            hardware_queue: Placement {
                firmware,
                bytes: bytes as u64,
                gpu: Some(scheduler.gpu_address(firmware, bytes)?),
            },
        })
    };
    let uma_bytes = uma::RING_SLOTS * uma::RING_SLOT_BYTES
        + 4 * PAGE
        + uma::BLOCKS as u64 * uma::BLOCK_BYTES;
    let start = window.next_va();
    let split = start.checked_add(uma_bytes).ok_or(EINVAL)?;
    let ring_bytes = uma::RING_SLOTS * uma::RING_SLOT_BYTES + PAGE;
    if gpu_window.start.checked_add(ring_bytes).ok_or(EINVAL)? > scheduler.gpu_range().start {
        return Err(ENOSPC);
    }
    let config = Config {
        window: start..window.end_va(),
        uma_firmware: start..split,
        firmware: split..window.end_va(),
        heap: Heap {
            base: CODE_BASE,
            range: USER_CODE_END..KERNEL_HEAP_END,
        },
        user: 0x100_0000_0000..gpu_window.start,
        uma_gpu: UmaGpu {
            ring: gpu_window.start,
            block_table: 0x74_0000_0000,
            blocks: [0x74_0010_0000, 0x74_0040_0000, 0x74_0070_0000],
        },
        uma_ring_bytes: ring_bytes,
        ta: describe(&queues[0])?,
        fragment: describe(&queues[1])?,
        target: frame::MAX_TARGET,
        ring_tail: true,
        parameters: pb_sizes,
    };
    RenderLayout::new_boxed(&config).inspect_err(|_| {
        dev_err!(dev, "g18: render layout failed\n");
    })
}

#[inline(never)]
fn init_uma_pool(
    dev: &Device<Bound>,
    image: &FirmwareImage,
    umapool_table: u32,
    layout: &RenderLayout<3>,
    pb_count: usize,
) -> Result {
    let uma_pool = uma::Pool {
        slot: POOL_SLOT,
        ring: layout.uma.ring.gpu.ok_or(EINVAL)? + uma::RING_SLOT_OFFSET,
        block_table: layout.uma.block_table.gpu.ok_or(EINVAL)?,
        growth: layout.uma.growth.firmware,
    };
    let uma_parameters = uma::Parameters {
        field_44: 0x1c0,
        field_98: 0,
        field_9c: 4,
        ..uma::COMPUTE_PARAMETERS
    };
    let uma_entry = uma::hardware_entry(&uma_pool, &uma_parameters).map_err(|_| EINVAL)?;
    image.initialize_uma_pool(umapool_table, POOL_SLOT, &uma_entry)?;
    dev_info!(
        dev,
        "g18: initialized UMA pool {}: {:#018x}/{:#018x}/{:#018x} and {} PB(s) starting at {}\n",
        POOL_SLOT,
        uma_entry[0],
        uma_entry[9],
        uma_entry[10],
        pb_count,
        PARAMETER_ID
    );
    Ok(())
}

#[inline(never)]
fn make_render_queue(
    drm: &crate::driver::AsahiDevice,
    manager: &Arc<crate::event::EventManager>,
    alloc: &mut crate::gpu::BoundKernelAllocators<'_>,
    list: u64,
    pipe: PipeType,
) -> Result<RenderQueue> {
    let ring = queue::new(alloc, list)?;
    let bytes = ksm::QUEUE_ENTRIES * ksm::ENTRY_BYTES;
    let memory = alloc.gpu.alloc_generic::<u8>(bytes, PAGE as usize, None)?;
    let hardware = GpuArray::empty(memory, bytes)?;
    let queue = workqueue::Queue::with_backend(
        drm,
        manager.clone(),
        Backend::new(ring.clone()),
        pipe,
        PRIORITY.into(),
        dm::RING_CAPACITY,
    )?;
    Ok(RenderQueue {
        queue,
        ring,
        hardware,
        fences: FenceContext::new(),
        config: None,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn build_client(
    drm: &crate::driver::AsahiDevice,
    manager: &Arc<crate::event::EventManager>,
    alloc: &mut crate::gpu::BoundKernelAllocators<'_>,
    scheduler: &mut super::kspace::SchedulerSpace,
    root_context: &mut GpuContext,
    window: &mut HostWindow,
    image: &FirmwareImage,
    gptbat_phys: PhysAddr,
    kernel_gpu_maps: &[(Range<u64>, PhysAddr)],
    layout: &RenderLayout<3>,
    pb_sizes: Sizes,
    table: u32,
    index: usize,
) -> Result<KBox<ClientQueuePair>> {
    let pb_id = PARAMETER_ID + index as u32;
    let client_notifier = QueueNotifier::new(alloc)?;
    let client_list = client_notifier.completion().list;
    let pair_queues = [
        make_render_queue(drm, manager, alloc, client_list, PipeType::Vertex)?,
        make_render_queue(drm, manager, alloc, client_list, PipeType::Fragment)?,
    ];
    let queue_state = alloc_queue_state(alloc)?;
    // SAFETY: The cluster is off; scheduler mirrors into context 0 before power-on.
    unsafe { scheduler.sync(root_context) }?;
    let bytes = ksm::QUEUE_ENTRIES * ksm::ENTRY_BYTES;
    let hardware_fw = [
        pair_queues[0].hardware.gpu_va().get(),
        pair_queues[1].hardware.gpu_va().get(),
    ];
    let hardware_gpu = [
        scheduler.gpu_address(hardware_fw[0], bytes)?,
        scheduler.gpu_address(hardware_fw[1], bytes)?,
    ];
    // SAFETY: `gptbat_phys` is the reserved GPTBAT page validated at bind time.
    let gptbat = unsafe { Gptbat::new(gptbat_phys) }?;
    let context_slot = CLIENT_FIRST_CONTEXT + index as u32;
    // SAFETY: `context_slot` is exclusively owned by this Render slot and dropped
    // only in `release_client_contexts()` after cluster power-off (or retained on fault).
    let mut ctx = unsafe { GpuContext::new(gptbat, context_slot, OAS) }?;
    for (range, phys) in kernel_gpu_maps.iter() {
        // SAFETY: Every recorded mapping points into permanent HostWindow or reserved image pages.
        unsafe { ctx.map(range.clone(), *phys) }?;
    }
    // Place all private per-slot Render kernel buffers inside the dedicated 32 MiB L2 slot
    // `SLOT_KERNEL_BASE..RENDER_HEAP_END` so any session's UAT can bind this Render slot in O(1).
    // Allocate GPU-only ring, target buffer, and scratch from pinned kernel pages (0 bytes in
    // HostWindow) so MAX_DIMENSION can scale to 4096x4096 without exhausting HostWindow.
    let mut pages = KVec::new();
    let mut next_gpu = SLOT_KERNEL_BASE;
    let client_ring =
        target::Ring::new(layout.target.ring, PAGE, true, true).map_err(|_| EINVAL)?;
    let ring_backing = client_ring.backing_bytes();
    let ring_gpu = next_gpu;
    alloc_mirrored_gpu_pages(
        &mut ctx,
        ring_gpu,
        ring_gpu + client_ring.mirror_offset(),
        ring_backing,
        PROT_GPU_SHARED_RW,
        &mut pages,
    )?;
    next_gpu = ring_gpu + ring_backing * 2;
    let buf_bytes = layout.buffer.bytes;
    let buffer_gpu = next_gpu;
    alloc_gpu_pages(&mut ctx, buffer_gpu, buf_bytes, PROT_GPU_FW_PRIV_RW, &mut pages)?;
    next_gpu = buffer_gpu + buf_bytes;
    let scratch_gpu = next_gpu;
    alloc_gpu_pages(
        &mut ctx,
        scratch_gpu,
        CLIENT_SCRATCH_BYTES,
        PROT_GPU_FW_SHARED_RW,
        &mut pages,
    )?;
    next_gpu = scratch_gpu + CLIENT_SCRATCH_BYTES;
    let mut params = Parameters::<3>::new(
        window.next_va()..window.end_va(),
        next_gpu..RENDER_HEAP_END,
        CODE_BASE,
        pb_sizes,
    )
    .ok_or(ENOSPC)?;
    let (c_pb_slots, c_pb_counter) = alloc_pb_arrays(alloc, &mut params)?;
    RenderJob::back_parameters(window, &mut ctx, &params, pb_id)?;

    let slot_l2_desc = ctx.l2_descriptor(SLOT_KERNEL_BASE)?;
    if slot_l2_desc == 0 {
        return Err(EINVAL);
    }
    ctx.publish()?;
    let pb_state = params.state(pb_id, 0, 0x6720, 0x2260);
    let descriptor = parameter::initial_descriptor(pb_state.page_list_gpu, pb_state.page_count)
        .map_err(|_| EINVAL)?;
    image.initialize_parameter_buffer(table, pb_id, descriptor)?;
    let idx = index as u16;
    Ok(KBox::init(
        init!(ClientQueuePair {
            context_slot,
            ids: [CLIENT_FIRST_QUEUE + idx * 2, CLIENT_FIRST_QUEUE + idx * 2 + 1],
            queues: pair_queues,
            notifier: client_notifier,
            hardware_gpu,
            hardware_fw,
            queue_state,
            parameter_id: pb_id,
            parameters: params,
            pb_slots: c_pb_slots,
            pb_counter: c_pb_counter,
            ring: client_ring,
            ring_gpu,
            buffer_gpu,
            scratch_gpu,
            pages,
            slot_l2_desc,
            next_ring_ticket: 1,
            ring_leases: KVec::new(),
            next_timestamp: 1,
            global_sequence: 1,
            next_slot: PARAMETER_SLOT,
            context_generation: 1,
            active_context: Some(ctx),
        }),
        GFP_KERNEL,
    )?)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn build_compute_slot(
    drm: &crate::driver::AsahiDevice,
    manager: &Arc<crate::event::EventManager>,
    alloc: &mut crate::gpu::BoundKernelAllocators<'_>,
    scheduler: &mut super::kspace::SchedulerSpace,
    root_context: &mut GpuContext,
    gptbat_phys: PhysAddr,
    kernel_gpu_maps: &[(Range<u64>, PhysAddr)],
    sizes: ChannelSizes,
    index: usize,
) -> Result<KBox<ComputeSlot>> {
    let notifier = QueueNotifier::new(alloc)?;
    let list = notifier.completion().list;
    let queue = make_render_queue(drm, manager, alloc, list, PipeType::Compute)?;
    // SAFETY: The cluster is off; scheduler mirrors into context 0 before power-on.
    unsafe { scheduler.sync(root_context) }?;
    let bytes = ksm::QUEUE_ENTRIES * ksm::ENTRY_BYTES;
    let hw_fw = queue.hardware.gpu_va().get();
    let hw_gpu = scheduler.gpu_address(hw_fw, bytes)?;
    // SAFETY: `gptbat_phys` is the reserved GPTBAT page validated at bind time.
    let gptbat = unsafe { Gptbat::new(gptbat_phys) }?;
    let context_slot = COMPUTE_FIRST_CONTEXT + index as u32;
    // SAFETY: `context_slot` is exclusively owned by this Compute slot and dropped
    // only in `release_client_contexts()` after cluster power-off (or retained on fault).
    let mut ctx = unsafe { GpuContext::new(gptbat, context_slot, OAS) }?;
    for (range, phys) in kernel_gpu_maps.iter() {
        // SAFETY: Every recorded mapping points into permanent HostWindow or reserved image pages.
        unsafe { ctx.map(range.clone(), *phys) }?;
    }
    // Allocate compute channel & preemption buffers from normal pinned kernel pages
    // (0 bytes consumed in HostWindow!) inside the disjoint 32 MiB `COMPUTE_SLOT_KERNEL_BASE` L2.
    let mut pages = KVec::new();
    let ch_bytes = sizes.total.checked_next_multiple_of(PAGE).ok_or(EINVAL)?;
    let pr_bytes = compute::PREEMPT_BYTES
        .checked_next_multiple_of(PAGE)
        .ok_or(EINVAL)?;
    let channel_gpu = COMPUTE_SLOT_KERNEL_BASE;
    let preempt_gpu = channel_gpu.checked_add(ch_bytes).ok_or(EINVAL)?;
    let end_gpu = preempt_gpu.checked_add(pr_bytes).ok_or(EINVAL)?;
    if end_gpu > KERNEL_HEAP_END {
        return Err(ENOSPC);
    }
    alloc_gpu_pages(&mut ctx, channel_gpu, ch_bytes, PROT_GPU_FW_SHARED_RW, &mut pages)?;
    alloc_gpu_pages(&mut ctx, preempt_gpu, pr_bytes, PROT_GPU_FW_SHARED_RW, &mut pages)?;
    let slot_l2_desc = ctx.l2_descriptor(COMPUTE_SLOT_KERNEL_BASE)?;
    if slot_l2_desc == 0 {
        return Err(EINVAL);
    }
    let queue_state = alloc_queue_state(alloc)?;
    ctx.publish()?;
    Ok(KBox::init(
        init!(ComputeSlot {
            context_slot,
            compute_id: CLIENT_FIRST_COMPUTE_QUEUE + index as u16,
            queue,
            hw_gpu,
            hw_fw,
            queue_state,
            channel_gpu,
            preempt_gpu,
            timestamp: 1,
            pages,
            notifier,
            slot_l2_desc,
            active_context: Some(ctx),
        }),
        GFP_KERNEL,
    )?)
}

impl RenderJob {
    #[inline(never)]
    pub(super) fn bind(
        dev: &Device<Bound>,
        node: &FwNode,
        image: &FirmwareImage,
        window: &mut HostWindow,
        context: &mut GpuContext,
        gptbat_phys: PhysAddr,
        setup: Setup<'_, '_>,
    ) -> Result<KBox<Self>> {
        let render_test = node.property_read_bool(c"hikari,render-test");
        let input = if render_test {
            Some(render_input::Input::load(dev)?)
        } else {
            None
        };
        if let Some(ref input) = input {
            if input.code_end()? > USER_CODE_END {
                return Err(ENOSPC);
            }
        }
        let Setup {
            drm,
            manager,
            alloc,
            scheduler,
            slot: job_slot,
            completion,
            gpu_window,
        } = setup;
        let queues = [
            make_render_queue(drm, &manager, alloc, completion.list, PipeType::Vertex)?,
            make_render_queue(drm, &manager, alloc, completion.list, PipeType::Fragment)?,
        ];

        // SAFETY: The cluster is off; the runtime retains the context and scheduler until it is off again.
        unsafe { scheduler.sync(context) }?;
        let pb_sizes = Sizes {
            slots: 80,
            scenes: 36,
            metric_stride: 64,
            scene_stride: 64,
            block_capacity: 1650,
            block_bytes: 0x80000,
        };
        let mut layout = build_layout(
            dev,
            window,
            &gpu_window,
            scheduler,
            completion,
            &queues,
            pb_sizes,
        )?;
        let (pb_slots, pb_counter) = alloc_pb_arrays(alloc, &mut layout.parameters)?;

        let mut kernel_gpu_maps = KVec::new();
        Self::back_shared_resources(window, context, &layout, &mut kernel_gpu_maps)?;
        OwnedJob::map_staged_recorded(dev, node, image, context, |range, phys| {
            kernel_gpu_maps.push((range, phys), GFP_KERNEL)?;
            Ok(())
        })?;

        let table: u32 = node
            .property_read(c"hikari,render-pbdesc-offset")
            .required_by(dev)?;
        let umapool_table: u32 = node
            .property_read(c"hikari,render-umapool-offset")
            .required_by(dev)?;

        let core_config: u32 = node.property_read(c"hikari,gpu-core-config").or(0);
        let compute_sizes = ChannelSizes::from_core_config(core_config);
        let mut shared_l2_slots = KVec::new();
        for (range, _) in kernel_gpu_maps.iter() {
            let mut slot_va = range.start & !(L2_SLOT_BYTES - 1);
            while slot_va < range.end {
                if !shared_l2_slots.iter().any(|&(va, _)| va == slot_va) {
                    let desc = context.l2_descriptor(slot_va)?;
                    if desc != 0 {
                        shared_l2_slots.push((slot_va, desc), GFP_KERNEL)?;
                    }
                }
                slot_va += L2_SLOT_BYTES;
            }
        }

        let mut output = None;
        let mut input_pages = 0usize;
        let mut output_va = 0u64;
        let mut clients = KVec::with_capacity(CLIENT_SLOTS, GFP_KERNEL)?;
        let mut compute_slots = KVec::with_capacity(COMPUTE_SLOTS, GFP_KERNEL)?;
        if let Some(ref input) = input {
            job::back_mirrored_recorded(
                window,
                context,
                layout.ring_buffer,
                Some(layout.ring_mappings()[1].gpu),
                &[],
                empty,
                |_, _| Ok(()),
            )?;
            job::back(window, context, layout.buffer, &[], empty)?;
            Self::back_parameters(window, context, &layout.parameters, PARAMETER_ID)?;
            input_pages = input.len();
            output_va = input.output;
            for index in 0..input.len() {
                let (gpu, data) = input.page(index)?;
                let page = job::back(
                    window,
                    context,
                    Placement {
                        firmware: window.next_va(),
                        gpu: Some(super::render_layout::user_gpu_address(gpu)),
                        bytes: PAGE,
                    },
                    &[(0, data)],
                    empty,
                )?;
                if gpu == input.output {
                    output = Some(page);
                }
            }
            if output.is_none() {
                return Err(EINVAL);
            }
            let state = layout.parameters.state(PARAMETER_ID, 0, 0x6720, 0x2260);
            let descriptor =
                parameter::initial_descriptor(state.page_list_gpu, state.page_count)
                    .map_err(|_| EINVAL)?;
            image.initialize_parameter_buffer(table, PARAMETER_ID, descriptor)?;
        } else {
            // Pre-create and publish decoupled Render (TA+Fragment) and Compute (CDM) hardware
            // slot pools while the cluster is off.
            for index in 0..CLIENT_SLOTS {
                let client = build_client(
                    drm,
                    &manager,
                    alloc,
                    scheduler,
                    context,
                    window,
                    image,
                    gptbat_phys,
                    &kernel_gpu_maps,
                    &layout,
                    pb_sizes,
                    table,
                    index,
                )?;
                clients.push(client, GFP_KERNEL)?;
            }
            if let Some(sizes) = compute_sizes {
                for index in 0..COMPUTE_SLOTS {
                    let cslot = build_compute_slot(
                        drm,
                        &manager,
                        alloc,
                        scheduler,
                        context,
                        gptbat_phys,
                        &kernel_gpu_maps,
                        sizes,
                        index,
                    )?;
                    compute_slots.push(cslot, GFP_KERNEL)?;
                }
            }
        }
        let gpu_window_start = gpu_window.start;
        // SAFETY: This profile owns this previously empty context-0 slot, and the cluster is still off.
        unsafe { context.share_with_context0(gpu_window) }?;
        let memory = alloc
            .shared
            .alloc_generic::<u8>(PAGE as usize, PAGE as usize, None)?;
        let mut times = GpuArray::empty(memory, PAGE as usize)?;
        times.as_mut_slice().fill(0);
        let queue_state = alloc_queue_state(alloc)?;
        dev_info!(
            dev,
            "g18: render resources ready: {} input pages, {} shared GPU maps ({} L2 slots), {} render slots + {} decoupled compute slots, output {:#x}, firmware end {:#x}\n",
            input_pages,
            kernel_gpu_maps.len(),
            shared_l2_slots.len(),
            clients.len(),
            compute_slots.len(),
            output_va,
            window.next_va()
        );
        let pb_count = clients.len().max(1);
        init_uma_pool(dev, image, umapool_table, &layout, pb_count)?;
        let census = Census::new()?;
        let user = input.map(|i| i.user);
        Ok(KBox::init(
            init!(Self {
                layout,
                queues,
                clients,
                compute_slots,
                compute_sizes,
                shared_l2_slots,
                census,
                times,
                queue_state,
                pb_slots,
                pb_counter,
                output,
                user,
                gpu_window_start,
                context_generation: 1,
                context_slot: job_slot,
                started: 0,
                next_timestamp: 1,
                global_sequence: 1,
                next_slot: PARAMETER_SLOT,
                next_ring_ticket: 1,
                ring_leases: KVec::new(),
            }),
            GFP_KERNEL,
        )?)
    }

    /// Activates the pre-published isolated hardware GPU context for client slot `client_index`.
    pub(super) fn activate_client_context(&mut self, client_index: usize) -> Result {
        let client = self.clients.get_mut(client_index).ok_or(EINVAL)?;
        if client.active_context.is_none() {
            return Err(ENODEV);
        }
        client.context_generation += 1;
        Ok(())
    }

    /// Marks a carved TA ring lease as retired and releases contiguous retired leases in FIFO order.
    pub(super) fn retire_ring_lease(&mut self, client_index: Option<usize>, ticket: u64) -> Result {
        let (ring, leases) = match client_index {
            Some(ci) => {
                let c: &mut ClientQueuePair = &mut **self.clients.get_mut(ci).ok_or(EINVAL)?;
                (&mut c.ring, &mut c.ring_leases)
            }
            None => (&mut self.layout.ring, &mut self.ring_leases),
        };
        if let Some(entry) = leases.iter_mut().find(|(t, _, _)| *t == ticket) {
            entry.2 = true;
        } else {
            return Err(EPROTO);
        }
        let mut drained = 0;
        while drained < leases.len() && leases[drained].2 {
            let bytes = leases[drained].1;
            ring.release_bytes(bytes).map_err(|_| EPROTO)?;
            drained += 1;
        }
        if drained > 0 {
            let remain = leases.len() - drained;
            for i in 0..remain {
                leases[i] = leases[i + drained];
            }
            leases.truncate(remain);
        }
        Ok(())
    }

    /// Releases or retains all active Render/Compute slot contexts and backing pages during teardown.
    pub(super) fn release_client_contexts(&mut self, cluster_off: bool) {
        for client in self.clients.iter_mut() {
            if let Some(ctx) = client.active_context.take() {
                if !cluster_off {
                    ctx.retain();
                }
            }
            if !cluster_off {
                let pages = core::mem::replace(&mut client.pages, KVec::new());
                core::mem::forget(pages);
            }
        }
        for cslot in self.compute_slots.iter_mut() {
            if let Some(ctx) = cslot.active_context.take() {
                if !cluster_off {
                    ctx.retain();
                }
            }
            if !cluster_off {
                let pages = core::mem::replace(&mut cslot.pages, KVec::new());
                core::mem::forget(pages);
            }
        }
    }

    fn back_shared_resources(
        window: &mut HostWindow,
        context: &mut GpuContext,
        layout: &RenderLayout<3>,
        records: &mut KVec<(Range<u64>, PhysAddr)>,
    ) -> Result {
        let pool = &layout.uma;
        let mut scratch = KVec::from_elem(0u8, uma::POOL_BYTES.max(uma::BLOCKS * 4), GFP_KERNEL)?;
        encoded(uma::encode_pool_with_parameters(
            (&mut scratch[..uma::POOL_BYTES])
                .try_into()
                .map_err(|_| EINVAL)?,
            &uma::Pool {
                slot: POOL_SLOT,
                ring: pool.ring.gpu.ok_or(EINVAL)? + uma::RING_SLOT_OFFSET,
                block_table: pool.block_table.gpu.ok_or(EINVAL)?,
                growth: pool.growth.firmware,
            },
            &uma::Parameters {
                field_44: 0x1c0,
                field_98: 0,
                field_9c: 4,
                ..uma::COMPUTE_PARAMETERS
            },
        ))?;
        backed_recorded(window, context, pool.pool, &scratch[..uma::POOL_BYTES], records)?;
        backed_recorded(window, context, pool.ring, &[], records)?;
        let blocks = pool.blocks.map(|block| block.gpu.unwrap());
        encoded(uma::encode_block_table(
            (&mut scratch[..uma::BLOCKS * 4])
                .try_into()
                .map_err(|_| EINVAL)?,
            &blocks,
        ))?;
        backed_recorded(
            window,
            context,
            pool.block_table,
            &scratch[..uma::BLOCKS * 4],
            records,
        )?;
        backed_recorded(window, context, pool.growth, &[], records)?;
        for block in pool.blocks {
            backed_recorded(window, context, block, &[], records)?;
        }
        Ok(())
    }

    #[inline(never)]
    fn back_parameters(
        window: &mut HostWindow,
        context: &mut GpuContext,
        parameters: &Parameters<3>,
        pb_id: u32,
    ) -> Result {
        let mut scratch = KVec::from_elem(0u8, parameters.page_list.bytes as usize, GFP_KERNEL)?;
        encoded(parameter::encode_state(
            (&mut scratch[..parameter::STATE_BYTES])
                .try_into()
                .map_err(|_| EINVAL)?,
            &parameters.state(pb_id, 0, 0x6720, 0x2260),
        ))?;
        job::back(window, context, parameters.state, &[(0, &scratch[..parameter::STATE_BYTES])], empty)?;
        encoded(parameter::encode_initial_control(
            (&mut scratch[..parameter::CONTROL_BYTES])
                .try_into()
                .map_err(|_| EINVAL)?,
            3,
            parameters.sizes.block_capacity,
        ))?;
        job::back(window, context, parameters.control, &[(0, &scratch[..parameter::CONTROL_BYTES])], empty)?;
        job::back(window, context, parameters.metrics, &[], empty)?;
        let offsets = parameters.block_offsets();
        let length = parameters.block_table.bytes as usize;
        encoded(parameter::encode_block_table(
            &mut scratch[..length],
            &offsets,
        ))?;
        job::back(window, context, parameters.block_table, &[(0, &scratch[..length])], empty)?;
        scratch.fill(0);
        parameter::encode_page_list(&mut scratch, &offsets, parameters.sizes.block_bytes)
            .map_err(|_| EINVAL)?;
        job::back_prot(
            window,
            context,
            parameters.page_list,
            PROT_GPU_FW_PRIV_RW,
            &[(0, &scratch)],
            empty,
        )?;
        job::back_prot(window, context, parameters.scenes, PROT_GPU_SHARED_RW, &[], empty)?;
        job::back_prot(window, context, parameters.discard, PROT_GPU_SHARED_RW, &[], empty)?;
        for block in parameters.blocks {
            job::back_prot(window, context, block, PROT_GPU_SHARED_RW, &[], empty)?;
        }
        Ok(())
    }

    pub(super) fn settled(&self) -> bool {
        let mut rings_ok = self
            .queues
            .iter()
            .all(|queue| queue::indices(&queue.ring).is_settled());
        let mut configs = self
            .queues
            .iter()
            .filter(|queue| queue.config.is_some())
            .count() as u32
            * 2;
        for client in self.clients.iter() {
            rings_ok &= client
                .queues
                .iter()
                .all(|queue| queue::indices(&queue.ring).is_settled());
            configs += client
                .queues
                .iter()
                .filter(|queue| queue.config.is_some())
                .count() as u32
                * 2;
        }
        for cslot in self.compute_slots.iter() {
            rings_ok &= queue::indices(&cslot.queue.ring).is_settled();
            if cslot.queue.config.is_some() {
                configs += 2;
            }
        }
        rings_ok && self.census.count() == configs
    }
}
