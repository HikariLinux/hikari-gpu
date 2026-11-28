// SPDX-License-Identifier: MIT

use kernel::{
    device::{Bound, Device},
    dma_fence,
    prelude::*,
    sync::{
        aref::ARef,
        barrier::{dma_mb, ordering::Read, ordering::Write},
        Arc,
    },
    time::Delta,
};

use crate::{
    event::EventValue,
    fw::g18::{
        compute::{self, ProgramState},
        fragment,
        ksm::{self, DataMaster},
        parameter, ta, uma,
    },
    workqueue,
};

use super::{
    channel::Channel,
    commands::{Config, Encoded, Kick},
    flight::{tracked, Done},
    frame,
    job::encoded,
    layout::PAGE,
    queue::{self, Backend, Publication},
    render_job::{RenderJob, RenderQueue, IDS, PARAMETER_ID, POOL_SLOT, PRIORITY},
    service::Service,
    Mailboxes, Stage, Startup,
};

const MASTERS: [DataMaster; 2] = [DataMaster::Vertex, DataMaster::Fragment];
const TIMEOUT: Delta = Delta::from_secs(3);

// SAFETY: Frame contains only integers and arrays/structures of integers; zero is valid throughout.
unsafe impl pin_init::Zeroable for frame::Frame {}

pub(super) struct RenderFlight {
    ta_done: Arc<Done>,
    fragment_done: Arc<Done>,
    ta_value: EventValue,
    fragment_value: EventValue,
    ring_ticket: u64,
    client_index: Option<usize>,
    _ta_entry: workqueue::Job<Backend>,
    _fragment_entry: workqueue::Job<Backend>,
}

impl RenderFlight {
    pub(super) fn fence(&self) -> ARef<dma_fence::Fence> {
        ARef::from(self.fragment_done.fence())
    }

    pub(super) fn retired(&self) -> Result<bool> {
        Ok(self.ta_done.retired()? && self.fragment_done.retired()?)
    }

    pub(super) fn ring_ticket(&self) -> u64 {
        self.ring_ticket
    }

    pub(super) fn client_index(&self) -> Option<usize> {
        self.client_index
    }
}

pub(super) struct ClientComputeFlight {
    done: Arc<Done>,
    client_index: usize,
    _entry: workqueue::Job<Backend>,
}

impl ClientComputeFlight {
    pub(super) fn fence(&self) -> ARef<dma_fence::Fence> {
        ARef::from(self.done.fence())
    }

    pub(super) fn retired(&self) -> Result<bool> {
        self.done.retired()
    }

    pub(super) fn client_index(&self) -> usize {
        self.client_index
    }
}

fn client_compute_config(job: &RenderJob, compute_slot: usize) -> Result<ksm::QueueConfig> {
    let cslot = job.compute_slots.get(compute_slot).ok_or(EINVAL)?;
    Ok(ksm::QueueConfig {
        gpu_address: cslot.hw_gpu,
        firmware_address: cslot.hw_fw,
        id: cslot.compute_id,
        priority: PRIORITY,
        data_master: DataMaster::Compute,
    })
}

fn kernel_config(job: &RenderJob, index: usize) -> Result<ksm::QueueConfig> {
    let layout = [job.layout.ta, job.layout.fragment][index];
    Ok(ksm::QueueConfig {
        gpu_address: layout.hardware_queue.gpu.ok_or(EINVAL)?,
        firmware_address: layout.hardware_queue.firmware,
        id: IDS[index],
        priority: PRIORITY,
        data_master: MASTERS[index],
    })
}

fn client_config(job: &RenderJob, client_index: usize, index: usize) -> Result<ksm::QueueConfig> {
    let client = job.clients.get(client_index).ok_or(EINVAL)?;
    Ok(ksm::QueueConfig {
        gpu_address: client.hardware_gpu[index],
        firmware_address: client.hardware_fw[index],
        id: client.ids[index],
        priority: PRIORITY,
        data_master: MASTERS[index],
    })
}

impl Channel {
    fn configure_pair_queue(
        &mut self,
        dev: &Device<Bound>,
        client_index: Option<usize>,
        index: usize,
    ) -> Result<(u64, u16, Publication)> {
        let Self {
            render, allocators, ..
        } = self;
        let job = render.as_deref_mut().ok_or(ENODEV)?;
        let initial = match client_index {
            Some(ci) => client_config(job, ci, index)?,
            None => kernel_config(job, index)?,
        };
        let (context_slot, frag_id, queue_state_va, pb_id, pb_state_fw) = match client_index {
            Some(ci) => {
                let c = &job.clients[ci];
                (
                    c.context_slot,
                    c.ids[1],
                    c.queue_state.gpu_va().get(),
                    c.parameter_id,
                    c.parameters.state.firmware,
                )
            }
            None => (
                job.context_slot,
                IDS[1],
                job.queue_state.gpu_va().get(),
                PARAMETER_ID,
                job.layout.parameters.state.firmware,
            ),
        };
        let binding = ksm::RenderConfig {
            data_master: initial.data_master,
            gpu_address: initial.gpu_address,
            firmware_address: initial.firmware_address,
            id: initial.id,
            priority: PRIORITY,
            initial: false,
            context: context_slot,
            qos: 1,
            pool: Some(ksm::Pool {
                state: job.layout.uma.pool.firmware,
                slot: POOL_SLOT,
                field_62: Some(1),
            }),
            parameter_buffer: (index == 0).then_some(ksm::ParameterBuffer {
                state: pb_state_fw,
                id: pb_id,
                field_130: 1,
                field_142: u32::from(frag_id),
            }),
            field_38: true,
            field_42: 0,
            field_74: queue_state_va,
            field_82: true,
            field_90: 0,
            field_94: context_slot,
            field_98: true,
            field_102: 1,
            field_110: false,
            field_114: 0,
        };
        let queue: &mut RenderQueue = match client_index {
            Some(ci) => &mut job.clients[ci].queues[index],
            None => &mut job.queues[index],
        };
        if queue.config.is_some() || !queue::indices(&queue.ring).has_room(2) {
            return Err(EBUSY);
        }
        let (done, report) = tracked(&queue.fences)?;
        let mut entry = queue.queue.new_job(ARef::from(done.fence()))?;
        let mut alloc = allocators.bind(dev);
        let registration = Config::new(&mut alloc.shared, 8, &job.census, (), |_va, bytes| {
            encoded(ksm::encode_config(bytes, &initial))
        })?;
        let binding = Config::new(&mut alloc.shared, 8, &job.census, (), |_va, bytes| {
            encoded(ksm::encode_render_config(bytes, &binding))
        })?;
        dev_info!(
            dev,
            "g18: render queue id={} (ctx {}): ring {:#x}, hardware {:#x}/{:#x}\n",
            initial.id,
            context_slot,
            queue.ring.gpu_va().get(),
            initial.firmware_address,
            initial.gpu_address
        );
        entry.add(registration, context_slot)?;
        entry.add_cb(binding, context_slot, report)?;
        entry.commit()?;
        let mut publication = None;
        entry.submit()?.run(&mut publication);
        queue.config = Some(done);
        Ok((
            queue.ring.gpu_va().get(),
            initial.id,
            publication.ok_or(EINVAL)?,
        ))
    }

    fn configure_client_compute_queue(
        &mut self,
        dev: &Device<Bound>,
        compute_slot: usize,
    ) -> Result<(u64, u16, Publication)> {
        let Self {
            render, allocators, ..
        } = self;
        let job = render.as_deref_mut().ok_or(ENODEV)?;
        let initial = client_compute_config(job, compute_slot)?;
        let (context_slot, queue_state_va) = {
            let c = &job.compute_slots[compute_slot];
            (c.context_slot, c.queue_state.gpu_va().get())
        };
        let binding = ksm::RenderConfig {
            data_master: initial.data_master,
            gpu_address: initial.gpu_address,
            firmware_address: initial.firmware_address,
            id: initial.id,
            priority: PRIORITY,
            initial: false,
            context: context_slot,
            qos: 1,
            pool: Some(ksm::Pool {
                state: job.layout.uma.pool.firmware,
                slot: POOL_SLOT,
                field_62: Some(1),
            }),
            parameter_buffer: None,
            field_38: true,
            field_42: 0,
            field_74: queue_state_va,
            field_82: true,
            field_90: 0,
            field_94: context_slot,
            field_98: true,
            field_102: 1,
            field_110: false,
            field_114: 0,
        };
        let queue = &mut job.compute_slots[compute_slot].queue;
        if queue.config.is_some() || !queue::indices(&queue.ring).has_room(2) {
            return Err(EBUSY);
        }
        let (done, report) = tracked(&queue.fences)?;
        let mut entry = queue.queue.new_job(ARef::from(done.fence()))?;
        let mut alloc = allocators.bind(dev);
        let registration = Config::new(&mut alloc.shared, 8, &job.census, (), |_va, bytes| {
            encoded(ksm::encode_config(bytes, &initial))
        })?;
        let binding = Config::new(&mut alloc.shared, 8, &job.census, (), |_va, bytes| {
            encoded(ksm::encode_render_config(bytes, &binding))
        })?;
        dev_info!(
            dev,
            "g18: compute queue id={} (ctx {}): ring {:#x}, hardware {:#x}/{:#x}\n",
            initial.id,
            context_slot,
            queue.ring.gpu_va().get(),
            initial.firmware_address,
            initial.gpu_address
        );
        entry.add(registration, context_slot)?;
        entry.add_cb(binding, context_slot, report)?;
        entry.commit()?;
        let mut publication = None;
        entry.submit()?.run(&mut publication);
        queue.config = Some(done);
        Ok((
            queue.ring.gpu_va().get(),
            initial.id,
            publication.ok_or(EINVAL)?,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn publish_client_compute(
        &mut self,
        dev: &Device<Bound>,
        service: &Service,
        compute_slot: usize,
        stream: u64,
        stream_bytes: u64,
        state: ProgramState,
    ) -> Result<(ClientComputeFlight, Publication, u64, u16)> {
        if !service.is_accepting() {
            return Err(ENODEV);
        }
        let Self {
            render,
            context,
            allocators,
            scheduler,
            pending,
            ..
        } = self;
        let job = render.as_deref_mut().ok_or(ENODEV)?;
        let root_context = context.as_mut().ok_or(ENODEV)?;
        let sizes = job.compute_sizes.ok_or(ENODEV)?;
        let qcfg = client_compute_config(job, compute_slot)?;

        let (context_slot, compute_id, ts, notifier, channel_gpu, preempt_gpu) = {
            let c = job.compute_slots.get(compute_slot).ok_or(EINVAL)?;
            if c.active_context.is_none() {
                return Err(ENOENT);
            }
            if !c.queue.queue.has_room(2) || !queue::indices(&c.queue.ring).has_room(2) {
                return Err(EBUSY);
            }
            (
                c.context_slot,
                c.compute_id,
                c.timestamp,
                c.notifier.completion().notifier,
                c.channel_gpu,
                c.preempt_gpu,
            )
        };
        let prev_ts = ts.checked_sub(1).ok_or(EINVAL)?;
        let pool_fw = job.layout.uma.pool.firmware;
        let state = ProgramState {
            uma_config: (state.uma_config & !0xffff) | u64::from(POOL_SLOT),
            ..state
        };

        let cq = &mut job.compute_slots[compute_slot].queue;
        let (done, report) = tracked(&cq.fences)?;
        let mut entry = cq.queue.new_job(ARef::from(done.fence()))?;
        let info = entry.event_info();
        let value = info.value.next();
        let stamp = compute::Stamp {
            address: info.stamp_pointer.into(),
            firmware_address: info.fw_stamp_pointer.into(),
            slot: info.slot,
            value: value.stamp(),
        };

        let mut alloc = allocators.bind(dev);
        let mut phases = [(0u64, 0u8); 2];
        let work = Encoded::<{ compute::WORK_BYTES }>::new(
            &mut alloc.gpu,
            PAGE as usize,
            &job.census,
            (),
            |va, bytes| {
                // SAFETY: Scheduler space is shared with context 0 via `root_context`.
                unsafe { scheduler.sync(root_context) }?;
                let work_gpu = scheduler.gpu_address(va, compute::WORK_BYTES)?;
                let cjob = compute::Job {
                    context: context_slot,
                    timestamp: ts,
                    work: work_gpu,
                    notifier,
                    stamp,
                    pool: pool_fw,
                    preempt: preempt_gpu,
                    stream,
                    stream_bytes,
                    channel: channel_gpu,
                    sizes,
                    state,
                };
                phases = cjob.phase_references();
                encoded(cjob.encode_work(bytes))
            },
        )?;
        let kick = Kick::new(&mut alloc.shared, 8, &job.census, (), |_va, bytes| {
            encoded(ksm::encode_kicks(bytes, &qcfg, 1, ts))
        })?;

        let cq = &mut job.compute_slots[compute_slot].queue;
        let ring_va = cq.ring.gpu_va().get();
        let parents = [ksm::Parent {
            timestamp: prev_ts,
            queue_id: compute_id as u8,
            dependency_type: 2,
        }];
        let mut events = [0u64; 4];
        events[uma::EVENT_BANK as usize] = 1u64 << context_slot;
        let mut hw_entry = [0u8; ksm::ENTRY_BYTES];
        encoded(ksm::encode_work(
            &mut hw_entry,
            &ksm::Work {
                priority: PRIORITY,
                timestamp: ts,
                queue_id: compute_id as u8,
                command: work.gpu_va().get(),
                queue: ring_va,
                qos: 1,
                qos_parameter: 8,
                parents: &parents,
                events,
                phases: &phases,
            },
        ))?;
        let hw_offset = ksm::entry_offset(ts);
        cq.hardware.as_mut_slice()[hw_offset..][..ksm::ENTRY_BYTES].copy_from_slice(&hw_entry);

        entry.add(work, context_slot)?;
        entry.add_cb(kick, context_slot, report)?;
        entry.next_seq();
        entry.commit()?;
        let submitted = entry.submit()?;
        let mut publication = None;
        job.compute_slots[compute_slot].notifier.start_job();
        submitted.run(&mut publication);
        *pending += 1;
        job.compute_slots[compute_slot].timestamp = ts + 1;
        Ok((
            ClientComputeFlight {
                done,
                client_index: compute_slot,
                _entry: entry,
            },
            publication.ok_or(EINVAL)?,
            ring_va,
            compute_id,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn publish_render_frame(
        &mut self,
        dev: &Device<Bound>,
        service: &Service,
        client_index: Option<usize>,
        width: u32,
        height: u32,
        rasterization_disabled: bool,
        user: frame::User,
    ) -> Result<(RenderFlight, [Publication; 2], [u64; 2], [u16; 2])> {
        if !service.is_accepting() {
            return Err(ENODEV);
        }
        let Self {
            render,
            context,
            allocators,
            scheduler,
            pending,
            ..
        } = self;
        let job = render.as_deref_mut().ok_or(ENODEV)?;
        let root_context = context.as_mut().ok_or(ENODEV)?;

        let (context_slot, context_generation, ids, ts, time_offset, parameter_id, global_seq, param_slot) =
            match client_index {
                Some(ci) => {
                    let c = job.clients.get(ci).ok_or(EINVAL)?;
                    if c.active_context.is_none() {
                        return Err(ENOENT);
                    }
                    if c.ring_leases.len() >= 2
                        || c.queues
                            .iter()
                            .any(|q| !q.queue.has_room(3) || !queue::indices(&q.ring).has_room(3))
                    {
                        return Err(EBUSY);
                    }
                    (
                        c.context_slot,
                        c.context_generation,
                        c.ids,
                        c.next_timestamp,
                        (1 + ci as u64) * 16,
                        c.parameter_id,
                        c.global_sequence,
                        c.next_slot,
                    )
                }
                None => {
                    if job.ring_leases.len() >= 2
                        || job
                            .queues
                            .iter()
                            .any(|q| !q.queue.has_room(3) || !queue::indices(&q.ring).has_room(3))
                    {
                        return Err(EBUSY);
                    }
                    (
                        job.context_slot,
                        job.context_generation,
                        IDS,
                        job.next_timestamp,
                        0,
                        PARAMETER_ID,
                        job.global_sequence,
                        job.next_slot,
                    )
                }
            };

        let prev_ts = ts.checked_sub(1).ok_or(EINVAL)?;
        let owned = match client_index {
            Some(ci) => {
                let c = &job.clients[ci];
                frame::Owned::for_client(
                    &job.layout,
                    &c.parameters,
                    c.ring_gpu,
                    c.buffer_gpu,
                    param_slot,
                    width,
                    height,
                )
            }
            None => frame::Owned::for_target(&job.layout, param_slot, width, height),
        }
        .map_err(|_| EINVAL)?;
        let (carve, carved_bytes) = match client_index {
            Some(ci) => {
                let c = &mut job.clients[ci];
                c.ring_leases.reserve(1, GFP_KERNEL)?;
                c.ring
                    .carve_segments(owned.target.ring)
                    .map_err(|_| EBUSY)?
            }
            None => {
                job.ring_leases.reserve(1, GFP_KERNEL)?;
                job.layout
                    .ring
                    .carve_segments(owned.target.ring)
                    .map_err(|_| EBUSY)?
            }
        };
        let release_on_err = |job: &mut RenderJob| match client_index {
            Some(ci) => {
                let _ = job.clients[ci].ring.release_bytes(carved_bytes);
            }
            None => {
                let _ = job.layout.ring.release_bytes(carved_bytes);
            }
        };

        let result = (|| -> Result<(RenderFlight, [Publication; 2], [u64; 2], [u16; 2])> {
            let (slot_record, pb_slots_slice, pb_counter_slice) = match client_index {
                Some(ci) => {
                    let c = &mut *job.clients[ci];
                    let rec = c
                        .parameters
                        .slot(param_slot, global_seq)
                        .map_err(|_| EINVAL)?;
                    (
                        rec,
                        c.pb_slots.as_mut_slice(),
                        c.pb_counter.as_mut_slice(),
                    )
                }
                None => {
                    let rec = job
                        .layout
                        .parameters
                        .slot(param_slot, global_seq)
                        .map_err(|_| EINVAL)?;
                    (
                        rec,
                        job.pb_slots.as_mut_slice(),
                        job.pb_counter.as_mut_slice(),
                    )
                }
            };
            let slot_off = param_slot as usize * parameter::SLOT_BYTES;
            let slot_slice: &mut [u8; parameter::SLOT_BYTES] = (&mut pb_slots_slice
                [slot_off..slot_off + parameter::SLOT_BYTES])
                .try_into()
                .map_err(|_| EINVAL)?;
            parameter::encode_slot(slot_slice, &slot_record);
            pb_counter_slice[..4].copy_from_slice(&(global_seq as u32).to_le_bytes());
            dma_mb(Write);

            let q_configs = match client_index {
                Some(ci) => [client_config(job, ci, 0)?, client_config(job, ci, 1)?],
                None => [kernel_config(job, 0)?, kernel_config(job, 1)?],
            };
            let queues: &mut [RenderQueue; 2] = match client_index {
                Some(ci) => &mut job.clients[ci].queues,
                None => &mut job.queues,
            };
            let (ta_done, ta_report) = tracked(&queues[0].fences)?;
            let (fragment_done, fragment_report) = tracked(&queues[1].fences)?;
            let mut ta_entry = queues[0].queue.new_job(ARef::from(ta_done.fence()))?;
            let mut fragment_entry = queues[1]
                .queue
                .new_job(ARef::from(fragment_done.fence()))?;
            let infos = [ta_entry.event_info(), fragment_entry.event_info()];
            let values = infos.each_ref().map(|info| info.value.next());
            let notifier = match client_index {
                Some(ci) => job.clients[ci].notifier.completion().notifier,
                None => job.layout.ta.completion.notifier,
            };
            let time_base = job.times.gpu_va().get() + time_offset;
            let inputs: [frame::Job; 2] = core::array::from_fn(|index| frame::Job {
                work: 0,
                sequence: if index == 0 { global_seq } else { 0 },
                notifier,
                stamp: frame::Stamp {
                    address: infos[index].stamp_pointer.into(),
                    firmware_address: infos[index].fw_stamp_pointer.into(),
                    value: values[index].stamp(),
                    slot: infos[index].slot,
                },
                queue: u32::from(ids[index]),
                timestamp: ts as u32,
                token: (ts << 32) | u64::from(ids[index]),
            });
            let mut input = frame::Input {
                context: context_slot,
                context_generation,
                ta: inputs[0],
                fragment: inputs[1],
                time_cells: [time_base, time_base + 8],
                parameter_id,
                pool_slot: POOL_SLOT,
                width,
                height,
                rasterization_disabled,
            };
            let mut frame = KBox::init(pin_init::zeroed::<frame::Frame>(), GFP_KERNEL)?;
            let mut alloc = allocators.bind(dev);
            let ta_work = Encoded::<{ ta::WORK_BYTES }>::new(
                &mut alloc.gpu,
                PAGE as usize,
                &job.census,
                (),
                |va, bytes| {
                    // SAFETY: Scheduler space is shared with context 0 via `root_context`.
                    unsafe { scheduler.sync(root_context) }?;
                    input.ta.work = scheduler.gpu_address(va, ta::WORK_BYTES)?;
                    encoded(frame.initialize(&owned, &carve, &input, &user))?;
                    encoded(frame.ta().encode_work(bytes))
                },
            )?;
            let fragment_work = Encoded::<{ fragment::WORK_BYTES }>::new(
                &mut alloc.gpu,
                PAGE as usize,
                &job.census,
                (),
                |va, bytes| {
                    // SAFETY: As above.
                    unsafe { scheduler.sync(root_context) }?;
                    input.fragment.work = scheduler.gpu_address(va, fragment::WORK_BYTES)?;
                    encoded(frame.initialize(&owned, &carve, &input, &user))?;
                    encoded(frame.fragment().encode_work(bytes))
                },
            )?;
            let works = [ta_work.gpu_va().get(), fragment_work.gpu_va().get()];
            let ta_phases = frame.ta().phase_references().map_err(|_| EINVAL)?;
            let fragment_phases = frame.fragment().phase_references().map_err(|_| EINVAL)?;
            let ta_parents = [ksm::Parent {
                timestamp: prev_ts,
                queue_id: ids[0] as u8,
                dependency_type: 1,
            }];
            let fragment_parents = [
                ksm::Parent {
                    timestamp: ts,
                    queue_id: ids[0] as u8,
                    dependency_type: 1,
                },
                ksm::Parent {
                    timestamp: prev_ts,
                    queue_id: ids[1] as u8,
                    dependency_type: 3,
                },
            ];
            let mut make_kick = |index| -> Result<_> {
                let qcfg = q_configs[index];
                Kick::new(&mut alloc.shared, 8, &job.census, (), |_va, bytes| {
                    encoded(ksm::encode_kicks(bytes, &qcfg, 1, ts))
                })
            };
            let [ta_kick, fragment_kick] = [make_kick(0)?, make_kick(1)?];
            let hw_offset = ksm::entry_offset(ts);
            let queues: &mut [RenderQueue; 2] = match client_index {
                Some(ci) => &mut job.clients[ci].queues,
                None => &mut job.queues,
            };
            let ring_vas = [
                queues[0].ring.gpu_va().get(),
                queues[1].ring.gpu_va().get(),
            ];
            for index in 0..2 {
                let queue = &mut queues[index];
                let mut bytes = [0; ksm::ENTRY_BYTES];
                encoded(ksm::encode_work(
                    &mut bytes,
                    &ksm::Work {
                        priority: PRIORITY,
                        timestamp: ts,
                        queue_id: ids[index] as u8,
                        command: works[index],
                        queue: ring_vas[index],
                        qos: 1,
                        qos_parameter: if index == 0 { 12 } else { 24 },
                        parents: if index == 0 {
                            &ta_parents
                        } else {
                            &fragment_parents
                        },
                        events: [0; 4],
                        phases: if index == 0 {
                            &ta_phases
                        } else {
                            &fragment_phases
                        },
                    },
                ))?;
                queue.hardware.as_mut_slice()[hw_offset..][..ksm::ENTRY_BYTES]
                    .copy_from_slice(&bytes);
            }
            ta_entry.add(ta_work, context_slot)?;
            ta_entry.add_cb(ta_kick, context_slot, ta_report)?;
            fragment_entry.add(fragment_work, context_slot)?;
            fragment_entry.add_cb(fragment_kick, context_slot, fragment_report)?;
            ta_entry.next_seq();
            fragment_entry.next_seq();
            ta_entry.commit()?;
            fragment_entry.commit()?;
            let ta_submitted = ta_entry.submit()?;
            let fragment_submitted = fragment_entry.submit()?;
            let mut publications = [None, None];
            match client_index {
                Some(ci) => job.clients[ci].notifier.start_job(),
                None => service.events.notifier().start_job(),
            }
            ta_submitted.run(&mut publications[0]);
            *pending += 1;
            match client_index {
                Some(ci) => job.clients[ci].notifier.start_job(),
                None => service.events.notifier().start_job(),
            }
            fragment_submitted.run(&mut publications[1]);
            *pending += 1;
            job.started += 1;
            let ring_ticket = match client_index {
                Some(ci) => {
                    let c = &mut job.clients[ci];
                    c.next_timestamp = ts + 1;
                    c.global_sequence = global_seq + 1;
                    let slots = c.parameters.sizes.slots;
                    c.next_slot = if param_slot + 1 < slots {
                        param_slot + 1
                    } else {
                        1
                    };
                    let ticket = c.next_ring_ticket;
                    c.next_ring_ticket += 1;
                    c.ring_leases
                        .push((ticket, carved_bytes, false), GFP_KERNEL)?;
                    ticket
                }
                None => {
                    job.next_timestamp = ts + 1;
                    job.global_sequence = global_seq + 1;
                    let slots = job.layout.parameters.sizes.slots;
                    job.next_slot = if param_slot + 1 < slots {
                        param_slot + 1
                    } else {
                        1
                    };
                    let ticket = job.next_ring_ticket;
                    job.next_ring_ticket += 1;
                    job.ring_leases
                        .push((ticket, carved_bytes, false), GFP_KERNEL)?;
                    ticket
                }
            };
            Ok((
                RenderFlight {
                    ta_done,
                    fragment_done,
                    ta_value: values[0],
                    fragment_value: values[1],
                    ring_ticket,
                    client_index,
                    _ta_entry: ta_entry,
                    _fragment_entry: fragment_entry,
                },
                [
                    publications[0].ok_or(EINVAL)?,
                    publications[1].ok_or(EINVAL)?,
                ],
                ring_vas,
                ids,
            ))
        })();
        if result.is_err() {
            release_on_err(job);
        }
        result
    }
}

impl<'bound> Startup<'_, 'bound> {
    pub(super) fn run_render(&mut self, mailboxes: &mut Mailboxes<'bound>) -> Result {
        let user = self.channel.render.as_ref().ok_or(ENODEV)?.user;
        let client_count = self.channel.render.as_ref().ok_or(ENODEV)?.clients.len();
        let compute_count = self
            .channel
            .render
            .as_ref()
            .ok_or(ENODEV)?
            .compute_slots
            .len();

        self.runtime.stage = Stage::QueueConfig;
        if user.is_some() {
            for (index, master) in MASTERS.into_iter().enumerate() {
                let (queue, id, publication) =
                    self.channel
                        .configure_pair_queue(self.runtime.dev, None, index)?;
                self.announce_for(mailboxes, queue, master, id as u8, publication)?;
            }
        } else {
            for ci in 0..client_count {
                for (index, master) in MASTERS.into_iter().enumerate() {
                    let (queue, id, publication) =
                        self.channel
                            .configure_pair_queue(self.runtime.dev, Some(ci), index)?;
                    self.announce_for(mailboxes, queue, master, id as u8, publication)?;
                }
            }
            for csi in 0..compute_count {
                let (queue, id, publication) = self
                    .channel
                    .configure_client_compute_queue(self.runtime.dev, csi)?;
                self.announce_for(mailboxes, queue, DataMaster::Compute, id as u8, publication)?;
            }
        }
        self.dm_settled()?;
        self.wait(TIMEOUT, |rt| {
            let job = rt.channel.render.as_ref().ok_or(ENODEV)?;
            if user.is_some() {
                Ok(job
                    .queues
                    .iter()
                    .all(|q| queue::indices(&q.ring).is_settled()))
            } else {
                Ok(job.clients.iter().all(|c| {
                    c.queues
                        .iter()
                        .all(|q| queue::indices(&q.ring).is_settled())
                }) && job
                    .compute_slots
                    .iter()
                    .all(|cs| queue::indices(&cs.queue.ring).is_settled()))
            }
        })?;
        dev_info!(
            self.runtime.dev,
            "g18: render+compute queue configurations consumed\n"
        );
        self.runtime.stage = Stage::Ksm;
        if user.is_some() {
            for index in 0..2 {
                let cfg = kernel_config(self.channel.render.as_deref().ok_or(ENODEV)?, index)?;
                self.runtime.ksm.configure(
                    usize::from(cfg.id),
                    cfg.gpu_address,
                    PRIORITY,
                    cfg.data_master,
                )?;
            }
        } else {
            for ci in 0..client_count {
                for index in 0..2 {
                    let cfg =
                        client_config(self.channel.render.as_deref().ok_or(ENODEV)?, ci, index)?;
                    self.runtime.ksm.configure(
                        usize::from(cfg.id),
                        cfg.gpu_address,
                        PRIORITY,
                        cfg.data_master,
                    )?;
                }
            }
            for csi in 0..compute_count {
                let cfg = client_compute_config(
                    self.channel.render.as_deref().ok_or(ENODEV)?,
                    csi,
                )?;
                self.runtime.ksm.configure(
                    usize::from(cfg.id),
                    cfg.gpu_address,
                    PRIORITY,
                    cfg.data_master,
                )?;
            }
            self.dm_settled()?;
            dev_info!(
                self.runtime.dev,
                "g18: decoupled render ({} slots) + compute ({} slots) ready for userspace submission (O(1) ttb0 switch)\n",
                client_count,
                compute_count
            );
            return Ok(());
        }

        let user = user.ok_or(ENODEV)?;
        self.runtime.stage = Stage::Job;
        let (flight, publications, ring_vas, ids) = self.channel.publish_render_frame(
            self.runtime.dev,
            &self.runtime.service,
            None,
            frame::TARGET.width,
            frame::TARGET.height,
            false,
            user,
        )?;
        for index in 0..2 {
            self.announce_for(
                mailboxes,
                ring_vas[index],
                MASTERS[index],
                ids[index] as u8,
                publications[index],
            )?;
        }
        self.wait(TIMEOUT, |_| flight.retired())?;
        let job = self.channel.render.as_mut().ok_or(ENODEV)?;
        if job.queues[0].queue.stamp() != Some(flight.ta_value)
            || job.queues[1].queue.stamp() != Some(flight.fragment_value)
        {
            return Err(EPROTO);
        }
        for queue in &mut job.queues {
            if !queue.config.as_ref().ok_or(EPROTO)?.retired()? {
                return Err(EPROTO);
            }
            queue.config.take();
        }
        job.retire_ring_lease(None, flight.ring_ticket())?;
        self.channel.pending = self.channel.pending.checked_sub(2).ok_or(EPROTO)?;
        drop(flight);
        self.dm_settled()?;
        self.wait(TIMEOUT, |rt| Ok(rt.channel.settled()))?;
        let window = self.runtime.window.as_ref().ok_or(ENODEV)?;
        let output = self
            .channel
            .render
            .as_ref()
            .ok_or(ENODEV)?
            .output
            .ok_or(ENODEV)?;
        dma_mb(Read);
        let mut mismatches = 0;
        for index in 0..64 * 64 {
            let actual = window.read32(output, index * 4)?;
            if actual != 0xff00_00ff {
                if mismatches == 0 {
                    dev_err!(
                        self.runtime.dev,
                        "g18: render pixel {}: {:#x}, expected 0xff0000ff\n",
                        index,
                        actual
                    );
                }
                mismatches += 1;
            }
        }
        if mismatches != 0 {
            dev_err!(
                self.runtime.dev,
                "g18: render mismatches {}/4096\n",
                mismatches
            );
            return Err(EPROTO);
        }
        dev_info!(
            self.runtime.dev,
            "g18: render complete: 4096/4096 RGBA8 pixels, both queues retired\n"
        );
        Ok(())
    }
}
