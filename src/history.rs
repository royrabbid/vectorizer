//! Undo history: a list of labelled snapshots with a cursor.
//!
//! The app records a snapshot whenever its state settles on a new value (a
//! slider released, a checkbox clicked, a colour removed...). Undo and redo
//! move the cursor and hand back the snapshot to restore. Recording after an
//! undo drops the steps that could have been redone, as in most editors.

use std::time::{Duration, Instant};

pub struct Entry<T> {
    pub label: String,
    /// What was changed (e.g. a setting's name). Consecutive changes to the
    /// same thing within the merge window become one step.
    key: String,
    pub state: T,
    at: Instant,
}

pub struct History<T> {
    entries: Vec<Entry<T>>,
    cursor: usize,
    limit: usize,
    merge_window: Duration,
    /// The top entry was just recorded (not reached by undo/redo), so a
    /// follow-up change to the same thing may merge into it.
    can_merge: bool,
}

impl<T: Clone + PartialEq> History<T> {
    pub fn new(initial: T, label: impl Into<String>) -> Self {
        Self::with_limits(initial, label, 200, Duration::from_millis(1000))
    }

    pub fn with_limits(initial: T, label: impl Into<String>, limit: usize, merge_window: Duration) -> Self {
        Self {
            entries: vec![Entry { label: label.into(), key: String::new(), state: initial, at: Instant::now() }],
            cursor: 0,
            limit: limit.max(2),
            merge_window,
            can_merge: false,
        }
    }

    pub fn current(&self) -> &T {
        &self.entries[self.cursor].state
    }

    /// Change the current snapshot without adding a step (for changes the
    /// user did not make, such as edits dropped when their colour vanished).
    pub fn current_mut(&mut self) -> &mut T {
        &mut self.entries[self.cursor].state
    }

    pub fn entries(&self) -> &[Entry<T>] {
        &self.entries
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Record `state` as a new step if it differs from the current one.
    /// `describe(before, after)` returns the step's key and label.
    pub fn record(&mut self, state: T, describe: impl Fn(&T, &T) -> (String, String)) -> bool {
        if state == *self.current() {
            return false;
        }
        let (key, label) = describe(self.current(), &state);
        let now = Instant::now();
        let at_top = self.cursor + 1 == self.entries.len();
        if self.can_merge && at_top && self.cursor > 0 {
            let top = &self.entries[self.cursor];
            if top.key == key && now.duration_since(top.at) < self.merge_window {
                let base = &self.entries[self.cursor - 1].state;
                if *base == state {
                    // Changed straight back: the step cancels out.
                    self.entries.pop();
                    self.cursor -= 1;
                    self.can_merge = false;
                    return true;
                }
                let (_, label) = describe(base, &state);
                let top = &mut self.entries[self.cursor];
                top.state = state;
                top.label = label;
                top.at = now;
                return true;
            }
        }
        self.entries.truncate(self.cursor + 1);
        self.entries.push(Entry { label, key, state, at: now });
        if self.entries.len() > self.limit {
            self.entries.remove(0);
        }
        self.cursor = self.entries.len() - 1;
        self.can_merge = true;
        true
    }

    pub fn can_undo(&self) -> bool {
        self.cursor > 0
    }

    pub fn can_redo(&self) -> bool {
        self.cursor + 1 < self.entries.len()
    }

    /// Label of the step undo would revert.
    pub fn undo_label(&self) -> Option<&str> {
        self.can_undo().then(|| self.entries[self.cursor].label.as_str())
    }

    /// Label of the step redo would re-apply.
    pub fn redo_label(&self) -> Option<&str> {
        self.can_redo().then(|| self.entries[self.cursor + 1].label.as_str())
    }

    pub fn undo(&mut self) -> Option<T> {
        self.can_undo().then(|| self.jump(self.cursor - 1)).flatten()
    }

    pub fn redo(&mut self) -> Option<T> {
        self.can_redo().then(|| self.jump(self.cursor + 1)).flatten()
    }

    /// Move to step `i` and return its snapshot.
    pub fn jump(&mut self, i: usize) -> Option<T> {
        if i >= self.entries.len() || i == self.cursor {
            return None;
        }
        self.cursor = i;
        self.can_merge = false;
        Some(self.entries[i].state.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn describe(a: &i32, b: &i32) -> (String, String) {
        ("n".into(), format!("{a} → {b}"))
    }

    fn other(a: &i32, b: &i32) -> (String, String) {
        (format!("k{b}"), format!("{a} → {b}"))
    }

    #[test]
    fn undo_redo_and_branching() {
        let mut h = History::with_limits(0, "Start", 100, Duration::ZERO);
        assert!(h.record(1, describe));
        assert!(h.record(2, describe));
        assert!(!h.record(2, describe), "no step for an unchanged state");
        assert_eq!(h.undo_label(), Some("1 → 2"));
        assert_eq!(h.undo(), Some(1));
        assert_eq!(h.undo(), Some(0));
        assert_eq!(h.undo(), None);
        assert_eq!(h.redo(), Some(1));
        // A new change after undo drops the redo branch.
        h.record(5, describe);
        assert!(!h.can_redo());
        let labels: Vec<_> = h.entries().iter().map(|e| e.label.as_str()).collect();
        assert_eq!(labels, ["Start", "0 → 1", "1 → 5"]);
        assert_eq!(h.jump(0), Some(0));
        assert_eq!(*h.current(), 0);
    }

    #[test]
    fn merges_repeated_changes_to_one_thing() {
        let mut h = History::with_limits(0, "Start", 100, Duration::from_secs(60));
        h.record(1, describe);
        h.record(2, describe);
        h.record(3, describe);
        assert_eq!(h.entries().len(), 2);
        assert_eq!(h.undo_label(), Some("0 → 3"));
        // Changing straight back cancels the step.
        h.record(0, describe);
        assert_eq!(h.entries().len(), 1);
        // Different keys never merge, and undo stops merging.
        h.record(1, other);
        h.record(2, other);
        assert_eq!(h.entries().len(), 3);
        h.undo();
        h.record(4, other);
        assert_eq!(h.entries().len(), 3);
        assert_eq!(h.undo_label(), Some("1 → 4"));
    }

    #[test]
    fn keeps_at_most_the_limit() {
        let mut h = History::with_limits(0, "Start", 5, Duration::ZERO);
        for i in 1..=20 {
            h.record(i, describe);
        }
        assert_eq!(h.entries().len(), 5);
        assert_eq!(*h.current(), 20);
        assert_eq!(h.entries()[0].state, 16);
    }
}
