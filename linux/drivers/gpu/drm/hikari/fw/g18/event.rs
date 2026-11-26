// SPDX-License-Identifier: MIT

//! Events that the firmware reports to the host, and the ring it reports them through.
//!
//! The ring follows the receive channel of the shared framework (`channel::RxChannel`): the
//! firmware writes an entry and then its write index; the host copies the entry and then moves
//! its read index, which is the only word of the ring that the host writes.

pub(crate) const ENTRY_BYTES: usize = 0x48;
pub(crate) const ENTRIES: u32 = 256;
pub(crate) const STATE_BYTES: usize = 0x30;
pub(crate) const RING_BYTES: usize = ENTRIES as usize * ENTRY_BYTES;

/// Index of the next entry the host reads.
const STATE_READ: usize = 0x00;
/// Index of the next entry the firmware writes.
const STATE_WRITE: usize = 0x20;

const TAG_FLAG: u32 = 1;
const FIRING_WORDS: usize = 4;

/// Number of stamp slots an event can name.
pub(crate) const SLOTS: u32 = 32 * FIRING_WORDS as u32;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum Event {
    /// The stamps of the slots whose bits are set in `firing` moved.
    Flag { firing: [u32; FIRING_WORDS] },
    /// An event this driver does not interpret, with the four words after its tag.
    Other { tag: u32, words: [u32; 4] },
}

/// The stamp slots whose bits are set in `firing`, in rising order.
pub(crate) fn firing_slots(firing: [u32; FIRING_WORDS]) -> impl Iterator<Item = u32> {
    (0..SLOTS).filter(move |slot| firing[(slot / 32) as usize] & (1 << (slot % 32)) != 0)
}

impl Event {
    /// Decodes a ring entry. Only the tag and the four words after it are read: the firmware
    /// leaves the rest of a flag entry as it found it.
    pub(crate) fn decode(entry: &[u8; ENTRY_BYTES]) -> Self {
        let word = |index: usize| {
            let mut bytes = [0; 4];
            bytes.copy_from_slice(&entry[index * 4..index * 4 + 4]);
            u32::from_le_bytes(bytes)
        };
        let words = [word(1), word(2), word(3), word(4)];
        match word(0) {
            TAG_FLAG => Event::Flag { firing: words },
            tag => Event::Other { tag, words },
        }
    }
}

/// Memory that holds a ring and its state, shared with the firmware.
pub(crate) trait Memory {
    type Error;
    /// Loads a word after every earlier load through this trait, so that what follows an
    /// index sees all the firmware stored before it stored that index.
    fn read32(&self, offset: usize) -> Result<u32, Self::Error>;
    /// As [`Self::read32()`].
    fn read64(&self, offset: usize) -> Result<u64, Self::Error>;
    /// Stores `value` after every earlier load and store through this trait has completed:
    /// the firmware may overwrite an entry as soon as it sees the index that releases it.
    fn write32(&self, offset: usize, value: u32) -> Result<(), Self::Error>;
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum RingError<E> {
    Memory(E),
    /// The firmware's write index is outside the ring.
    WriteIndex(u32),
}

impl<E> From<E> for RingError<E> {
    fn from(error: E) -> Self {
        RingError::Memory(error)
    }
}

/// The host's end of the indices of a ring that the firmware fills.
#[derive(Debug)]
pub(crate) struct Reader {
    state: usize,
    entries: u32,
    read: u32,
}

impl Reader {
    /// The reader of a ring of `entries` entries whose state is at offset `state` of its
    /// memory and that the host has not read from.
    pub(crate) fn new(state: usize, entries: u32) -> Self {
        Self {
            state,
            entries,
            read: 0,
        }
    }

    /// Whether neither side has used the ring.
    pub(crate) fn is_unused<M: Memory>(&self, memory: &M) -> Result<bool, M::Error> {
        Ok(memory.read32(self.state + STATE_READ)? == 0
            && memory.read32(self.state + STATE_WRITE)? == 0)
    }

    fn write_index<M: Memory>(&self, memory: &M) -> Result<u32, RingError<M::Error>> {
        match memory.read32(self.state + STATE_WRITE)? {
            index if index < self.entries => Ok(index),
            index => Err(RingError::WriteIndex(index)),
        }
    }

    /// Gives the entries before `next` back to the firmware.
    fn release<M: Memory>(&mut self, memory: &M, next: u32) -> Result<(), M::Error> {
        memory.write32(self.state + STATE_READ, next)?;
        self.read = next;
        Ok(())
    }

    /// Gives every published entry back to the firmware unread. Returns how many there were.
    pub(crate) fn discard<M: Memory>(&mut self, memory: &M) -> Result<u32, RingError<M::Error>> {
        let write = self.write_index(memory)?;
        let published = (write + self.entries - self.read) % self.entries;
        if published != 0 {
            self.release(memory, write)?;
        }
        Ok(published)
    }
}

/// The host's end of the event ring.
#[derive(Debug)]
pub(crate) struct Ring {
    reader: Reader,
    entries: usize,
}

impl Ring {
    /// A ring whose state and entries are at these offsets of its memory and that the host has
    /// not read from.
    pub(crate) fn new(state: usize, entries: usize) -> Self {
        Self {
            reader: Reader::new(state, ENTRIES),
            entries,
        }
    }

    /// Whether neither side has used the ring.
    pub(crate) fn is_unused<M: Memory>(&self, memory: &M) -> Result<bool, M::Error> {
        self.reader.is_unused(memory)
    }

    /// Whether the firmware published an entry that the host has not taken.
    pub(crate) fn has_entry<M: Memory>(&self, memory: &M) -> Result<bool, RingError<M::Error>> {
        Ok(self.reader.write_index(memory)? != self.reader.read)
    }

    /// Takes the oldest entry out of the ring, if there is one, and gives its place back to
    /// the firmware.
    pub(crate) fn pop<M: Memory>(
        &mut self,
        memory: &M,
    ) -> Result<Option<Event>, RingError<M::Error>> {
        if !self.has_entry(memory)? {
            return Ok(None);
        }
        let base = self.entries + self.reader.read as usize * ENTRY_BYTES;
        let mut entry = [0; ENTRY_BYTES];
        for (index, bytes) in entry.chunks_exact_mut(8).enumerate() {
            bytes.copy_from_slice(&memory.read64(base + index * 8)?.to_le_bytes());
        }
        self.reader
            .release(memory, (self.reader.read + 1) % ENTRIES)?;
        Ok(Some(Event::decode(&entry)))
    }
}
