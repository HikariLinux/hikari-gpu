// SPDX-License-Identifier: MIT

//! Work submission: the data master ring that announces the work of a firmware queue.

use kernel::{
    prelude::*,
    time::Delta, //
};

use crate::fw::g18::{
    dm,
    ksm::DataMaster, //
};

use super::{
    channel::Channel,
    queue::Publication,
    role::{
        EP_PEER,
        MSG_DM_DOORBELL, //
    },
    service::Service,
    window::HostPage,
    Mailboxes,
    Startup, //
};

const DM_TIMEOUT: Delta = Delta::from_secs(2);

impl Channel {
    pub(super) fn publish_dm(
        &mut self,
        service: &Service,
        queue: u64,
        publication: Publication,
    ) -> Result {
        self.publish_dm_for(service, queue, DataMaster::Compute, 0, publication)
    }

    pub(super) fn publish_dm_for(
        &mut self,
        service: &Service,
        queue: u64,
        data_master: DataMaster,
        channel: u8,
        publication: Publication,
    ) -> Result {
        let mut entry = [0; dm::ENTRY_BYTES];
        let head = u16::try_from(publication.head)?;
        dm::encode_entry_with_channel(
            &mut entry,
            queue,
            data_master,
            head,
            channel,
            publication.new,
        );
        let write = match data_master {
            DataMaster::Compute => &mut self.dm_write,
            _ => &mut self.render_dm_write[data_master as usize],
        };
        *write = service.image.dm_publish_for(data_master, *write, &entry)?;
        self.announced += 1;
        Ok(())
    }

    fn dm_at(&self, service: &Service) -> Result<bool> {
        if !service.image.dm_at(self.dm_write)? {
            return Ok(false);
        }
        if self.render.is_some() {
            for master in [DataMaster::Vertex, DataMaster::Fragment] {
                if !service
                    .image
                    .dm_at_for(master, self.render_dm_write[master as usize])?
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    pub(super) fn settle(&mut self, service: &Service) -> Result<bool> {
        if self.dm_at(service)? {
            self.announced = 0;
        }
        Ok(self.announced == 0 && self.settled())
    }
}

impl<'bound> Startup<'_, 'bound> {
    /// Tells the data master what was published in the queue at firmware address `queue`.
    /// The announcement counts as unsettled from the moment the firmware can see it.
    pub(super) fn announce(
        &mut self,
        mailboxes: &mut Mailboxes<'bound>,
        queue: u64,
        publication: Publication,
    ) -> Result {
        self.announce_for(mailboxes, queue, DataMaster::Compute, 0, publication)
    }

    pub(super) fn announce_for(
        &mut self,
        mailboxes: &mut Mailboxes<'bound>,
        queue: u64,
        data_master: DataMaster,
        channel: u8,
        publication: Publication,
    ) -> Result {
        self.channel.publish_dm_for(
            &self.runtime.service,
            queue,
            data_master,
            channel,
            publication,
        )?;
        mailboxes
            .gfx
            .send_message(EP_PEER, (MSG_DM_DOORBELL & !3) | data_master as u64)
    }

    /// Waits until the firmware consumed every announcement.
    pub(super) fn dm_settled(&mut self) -> Result {
        self.wait(DM_TIMEOUT, |rt| rt.channel.dm_at(&rt.runtime.service))?;
        self.channel.announced = 0;
        Ok(())
    }

    /// Publishes the first `head` ring entries of the one-shot queue in the host page `queue`
    /// and waits until the firmware consumed them. `new` marks the first submission of a queue.
    pub(super) fn submit(
        &mut self,
        mailboxes: &mut Mailboxes<'bound>,
        queue: HostPage,
        head: u32,
        new: bool,
    ) -> Result {
        let window = self.runtime.window.as_ref().ok_or(ENODEV)?;
        if window.read32(queue, dm::QUEUE_WRITE)? != head {
            window.store32(queue, dm::QUEUE_WRITE, head)?;
        }
        self.announce(mailboxes, queue.va(), Publication { head, new })?;
        self.dm_settled()?;
        self.wait(DM_TIMEOUT, |rt| {
            let window = rt.runtime.window.as_ref().ok_or(ENODEV)?;
            Ok(window.read32(queue, dm::QUEUE_DONE)? == head)
        })
    }
}
