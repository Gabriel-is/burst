//! Lesson 13: where does a training step's time go?
//!
//! A tiny profiler built into autograd, off unless [`start`] is called on this thread.
//! - **Forward:** every op ends by recording itself (`Var::from_op`). The time since the last
//!   op was recorded is charged to this op, so each op's share is "the time it took to compute
//!   my output". Call [`mark`] before a forward pass so the gap before the first op isn't counted.
//! - **Backward:** each op's backward rule is timed directly. Adding gradients together
//!   (`accumulate`) and the rest of `backward` (sorting the graph, clearing old gradients) get
//!   their own rows.
//!
//! An op's name comes free from Rust: the backward rule is a closure, and its type name is
//! something like `burst::autograd::Var::softmax::{{closure}}`, so the op is `softmax`.

use std::cell::{Cell, RefCell};
use std::time::Instant;

/// One op's time, added up since [`start`]. Seconds.
#[derive(Clone, Debug, Default)]
pub struct Row {
    pub name: &'static str,
    pub calls: u64,
    pub forward: f64,
    pub backward: f64,
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static LAST: Cell<Option<Instant>> = const { Cell::new(None) };
    static ROWS: RefCell<Vec<Row>> = const { RefCell::new(Vec::new()) };
}

/// Start counting on this thread (clearing anything counted before).
pub fn start() {
    ROWS.with(|r| r.borrow_mut().clear());
    ON.with(|c| c.set(true));
    mark();
}

/// Stop counting; return every op's row, slowest first.
pub fn stop() -> Vec<Row> {
    ON.with(|c| c.set(false));
    let mut rows = ROWS.with(|r| std::mem::take(&mut *r.borrow_mut()));
    rows.sort_by(|a, b| (b.forward + b.backward).total_cmp(&(a.forward + a.backward)));
    rows
}

/// Reset the forward clock (call just before a forward pass).
pub fn mark() {
    LAST.with(|c| c.set(Some(Instant::now())));
}

pub(crate) fn on() -> bool {
    ON.with(|c| c.get())
}

/// `burst::autograd::Var::softmax::{{closure}}` -> `softmax`.
fn short_name(full: &'static str) -> &'static str {
    let trimmed = full.split("::{{closure}}").next().unwrap_or(full);
    trimmed.rsplit("::").next().unwrap_or(trimmed)
}

fn add(name: &'static str, forward: f64, backward: f64, calls: u64) {
    let name = short_name(name);
    ROWS.with(|r| {
        let mut rows = r.borrow_mut();
        let row = match rows.iter_mut().position(|row| row.name == name) {
            Some(i) => &mut rows[i],
            None => {
                rows.push(Row { name, ..Row::default() });
                rows.last_mut().unwrap()
            }
        };
        row.calls += calls;
        row.forward += forward;
        row.backward += backward;
    });
}

/// An op just recorded itself: charge it the time since the last one.
pub(crate) fn op_recorded(name: &'static str) {
    let now = Instant::now();
    let since = LAST
        .with(|c| c.replace(Some(now)))
        .map_or(0.0, |t| (now - t).as_secs_f64());
    add(name, since, 0.0, 1);
}

/// A backward rule (or a piece of `backward` itself) took this long.
pub(crate) fn backward_took(name: &'static str, secs: f64) {
    add(name, 0.0, secs, 0);
}
