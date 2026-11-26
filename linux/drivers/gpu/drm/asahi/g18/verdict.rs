// SPDX-License-Identifier: MIT

//! What replacing a queue page under the running firmware showed.

/// What the host saw after it submitted the queue of the new page.
#[derive(Debug, Copy, Clone)]
pub(crate) struct Observation {
    /// The firmware completed the queue of the new page in time.
    pub(crate) completed: bool,
    /// A coprocessor crashed or sent a message the driver does not know.
    pub(crate) faulted: bool,
    /// The data master took the ring entry that named the queue.
    pub(crate) entry_consumed: bool,
    /// The withdrawn page holds what it held before it was withdrawn.
    pub(crate) old_unchanged: bool,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum Verdict {
    Replaced,
    OldPageWrittenToo,
    Faulted,
    EntryNotConsumed,
    OldPageWritten,
    NewPageUntouched,
}

impl Verdict {
    /// A fault outranks everything else, since what follows it means nothing.
    pub(crate) fn of(seen: Observation) -> Self {
        match seen {
            Observation { faulted: true, .. } => Verdict::Faulted,
            Observation {
                entry_consumed: false,
                ..
            } => Verdict::EntryNotConsumed,
            Observation {
                completed: true,
                old_unchanged: true,
                ..
            } => Verdict::Replaced,
            Observation {
                completed: true, ..
            } => Verdict::OldPageWrittenToo,
            Observation {
                old_unchanged: false,
                ..
            } => Verdict::OldPageWritten,
            _ => Verdict::NewPageUntouched,
        }
    }

    /// Only this outcome lets the driver go on.
    pub(crate) fn passed(self) -> bool {
        self == Verdict::Replaced
    }

    pub(crate) fn text(self) -> &'static str {
        match self {
            Verdict::Replaced => "new page completed, old page unchanged",
            Verdict::OldPageWrittenToo => "new page completed, but old page changed",
            Verdict::Faulted => "firmware crashed or sent an unknown message",
            Verdict::EntryNotConsumed => "ring entry not consumed",
            Verdict::OldPageWritten => "old page changed: stale translation",
            Verdict::NewPageUntouched => {
                "ring entry consumed, new page not completed: stale translation or queue ignored"
            }
        }
    }
}
