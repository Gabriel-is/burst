//! Surgical tweaking: read and change what a model is thinking, mid-forward-pass.
//!
//! A **tap** is a named point in a computation. The model calls [`tap`] at each one and carries
//! on with whatever comes back. By default that is its own input, unchanged and untouched, so a
//! model with no hooks attached computes exactly what it computed before taps existed —
//! bit for bit, which there is a test for.
//!
//! Attach a hook and you can:
//!
//! - **read** a tensor mid-pass without stopping the pass ([`watch`], [`record`]),
//! - **change** it and let the model continue with your version ([`on`]) — add a vector, scale
//!   it, zero a feature, replace it outright.
//!
//! That second one is what a steering vector *is*: a direction added to the residual stream at
//! inference, with a coefficient. There is no training run in it, nothing is saved, and it is
//! reversible by dropping a guard. Dials, in other words — which is the whole reason this
//! module exists.
//!
//! # Cheap enough to leave in
//!
//! The requirement was that taps stay compiled in rather than being a debug build. So the fast
//! path is: **one thread-local read of a `bool`, and return the input.** No allocation, no name
//! comparison, no `Vec` walk, no autograd node. `examples/hooks.rs` measures what that costs
//! against a build with the taps removed; the figure is in `rust/README.md` beside the command.
//!
//! # Names
//!
//! Taps are named with dots, like `block.0.resid`. A pattern can end in `*`, which matches any
//! suffix, so `block.*` catches every block and `*` catches everything. That is the whole
//! matching language: no regex, no dependency, and nothing to learn.
//!
//! # Hooks and determinism
//!
//! A hook is part of the computation. Two runs with the same hooks give the same bits; two runs
//! with different hooks are different runs, and should be — that is the point of a dial. What
//! this module does *not* do is let a hook be registered and then silently forgotten: every
//! registration returns a guard, and dropping the guard removes it.
//!
//! The thing to be careful about is the same one as everywhere else in burst: a hook that reads
//! the clock, or a random number from an unseeded source, makes the run unrepeatable, and
//! nothing here can tell. Seed anything random in a hook, as the rest of burst does.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::autograd::Var;
use crate::tensor::Tensor;

thread_local! {
    /// The fast path's whole question. Kept separate from the list so the common case never
    /// touches a `RefCell` or a `Vec`.
    static ANY: Cell<bool> = const { Cell::new(false) };
    static HOOKS: RefCell<Vec<Entry>> = const { RefCell::new(Vec::new()) };
    static NEXT_ID: Cell<u64> = const { Cell::new(0) };
}

/// `Rc` rather than `Box` so a hook can be lifted out of the list and called with no borrow
/// held — see [`tap_slow`]. A hook is free to attach or drop hooks, including itself.
type Change = std::rc::Rc<dyn Fn(&str, &Var) -> Option<Var>>;

struct Entry {
    id: u64,
    pattern: String,
    change: Change,
}

/// Does `pattern` match `name`? Either exactly, or as a prefix when the pattern ends in `*`.
pub fn matches(pattern: &str, name: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => name.starts_with(prefix),
        None => pattern == name,
    }
}

/// A registered hook. Dropping it removes the hook, so a hook cannot outlive the scope that
/// meant to use it.
pub struct Attached {
    id: u64,
}

impl Drop for Attached {
    fn drop(&mut self) {
        HOOKS.with(|h| {
            let mut h = h.borrow_mut();
            h.retain(|e| e.id != self.id);
            if h.is_empty() {
                ANY.with(|a| a.set(false));
            }
        });
    }
}

fn attach(pattern: impl Into<String>, change: Change) -> Attached {
    let id = NEXT_ID.with(|n| {
        let id = n.get();
        n.set(id + 1);
        id
    });
    HOOKS.with(|h| h.borrow_mut().push(Entry { id, pattern: pattern.into(), change }));
    ANY.with(|a| a.set(true));
    Attached { id }
}

/// Change what the model sees at every tap matching `pattern`. Return `None` to leave it alone.
///
/// ```no_run
/// # use burst::{hooks, autograd::Var};
/// # let steering = Var::constant(burst::tensor::Tensor::zeros(&[4]));
/// // A steering vector: one direction, one coefficient, reversible by dropping `_dial`.
/// let _dial = hooks::on("block.1.resid", move |_name, x| Some(x + &steering.scale(0.8)));
/// ```
pub fn on(pattern: impl Into<String>, f: impl Fn(&str, &Var) -> Option<Var> + 'static) -> Attached {
    attach(pattern, std::rc::Rc::new(f))
}

/// Watch every tap matching `pattern` without changing anything. The closure cannot return a
/// replacement, so a watcher cannot accidentally become a modifier.
pub fn watch(pattern: impl Into<String>, f: impl Fn(&str, &Var) + 'static) -> Attached {
    attach(
        pattern,
        std::rc::Rc::new(move |name, x| {
            f(name, x);
            None
        }),
    )
}

/// What a [`record`] collected: the tap's name and the numbers that went through it, in the
/// order they happened.
pub type Recorded = Rc<RefCell<Vec<(String, Tensor)>>>;

/// Collect every tensor passing through taps matching `pattern`.
///
/// This copies each one, so it costs memory proportional to what goes through it. Use a narrow
/// pattern, or [`crate::trajectory`] if what you want is a long run streamed to disk rather
/// than a short one held in memory.
pub fn record(pattern: impl Into<String>) -> (Attached, Recorded) {
    let into: Recorded = Rc::new(RefCell::new(Vec::new()));
    let sink = Rc::clone(&into);
    let attached = watch(pattern, move |name, x| {
        sink.borrow_mut().push((name.to_string(), x.value()));
    });
    (attached, into)
}

/// Is anything attached on this thread? The fast path's question, exposed because a benchmark
/// needs to be able to assert it is answering "no".
pub fn any() -> bool {
    ANY.with(|a| a.get())
}

/// Remove every hook on this thread. Mostly for tests: prefer dropping the guards.
pub fn clear() {
    HOOKS.with(|h| h.borrow_mut().clear());
    ANY.with(|a| a.set(false));
}

/// A named point in a computation.
///
/// With nothing attached this is one `bool` read and a clone of a `Var` (which is a refcount
/// bump, not a copy of the numbers). It is on the hot path of every forward pass, so it stays
/// that cheap on purpose.
#[inline]
pub fn tap(name: &str, x: &Var) -> Var {
    if !ANY.with(|a| a.get()) {
        return x.clone();
    }
    tap_slow(name, x)
}

/// The part that is allowed to be slow, kept out of [`tap`] so the fast path stays small enough
/// to inline.
#[cold]
fn tap_slow(name: &str, x: &Var) -> Var {
    // The matching hooks are lifted out of the list — as `Rc` clones, not references — and the
    // borrow is released before any of them is called. Calling a hook while holding the borrow
    // would panic with "RefCell already borrowed" the moment a hook attached or dropped another
    // hook, and a hook that adjusts its own dials is a thing this module is explicitly for.
    // (There is a test. It failed, which is how this comment came to exist.)
    let applicable: Vec<(u64, Change)> = HOOKS.with(|h| {
        h.borrow()
            .iter()
            .filter(|e| matches(&e.pattern, name))
            .map(|e| (e.id, std::rc::Rc::clone(&e.change)))
            .collect()
    });
    let mut out = x.clone();
    for (id, change) in applicable {
        // A hook may have been dropped by an earlier hook in this same list. Skip it if so:
        // holding an Rc keeps the closure alive, but a dropped hook should not still fire.
        let still_attached = HOOKS.with(|h| h.borrow().iter().any(|e| e.id == id));
        if !still_attached {
            continue;
        }
        let replacement = change(name, &out);
        if let Some(v) = replacement {
            assert_eq!(
                v.shape(),
                out.shape(),
                "a hook on tap {name:?} returned shape {:?} where the model expects {:?}. \
                 A tap can change the numbers, not the shape of the computation",
                v.shape(),
                out.shape()
            );
            out = v;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::determinism::Digest;

    fn v(xs: &[f32]) -> Var {
        Var::constant(Tensor::from_vec(xs.to_vec(), &[xs.len()]))
    }

    #[test]
    fn with_nothing_attached_a_tap_returns_its_input_untouched() {
        clear();
        let x = v(&[1.0, 2.0, 3.0]);
        let out = tap("anywhere", &x);
        assert_eq!(Digest::of_f32(&out.value().to_vec()), Digest::of_f32(&x.value().to_vec()));
        assert!(!any());
    }

    #[test]
    fn a_hook_changes_what_comes_back() {
        clear();
        let _h = on("a.b", |_, x| Some(x.scale(2.0)));
        assert_eq!(tap("a.b", &v(&[1.0, 2.0])).value().to_vec(), vec![2.0, 4.0]);
        // A tap with another name is not touched.
        assert_eq!(tap("a.c", &v(&[1.0, 2.0])).value().to_vec(), vec![1.0, 2.0]);
    }

    #[test]
    fn returning_none_leaves_it_alone() {
        clear();
        let _h = on("*", |_, _| None);
        assert_eq!(tap("whatever", &v(&[5.0])).value().to_vec(), vec![5.0]);
    }

    #[test]
    fn dropping_the_guard_removes_the_hook() {
        clear();
        {
            let _h = on("x", |_, x| Some(x.scale(0.0)));
            assert_eq!(tap("x", &v(&[7.0])).value().to_vec(), vec![0.0]);
            assert!(any());
        }
        assert!(!any(), "the fast path must go back to being fast");
        assert_eq!(tap("x", &v(&[7.0])).value().to_vec(), vec![7.0]);
    }

    #[test]
    fn patterns_match_a_suffix_wildcard_and_nothing_else() {
        assert!(matches("a.b", "a.b"));
        assert!(!matches("a.b", "a.bc"));
        assert!(matches("a.*", "a.b"));
        assert!(matches("a.*", "a.b.c"));
        assert!(!matches("a.*", "b.a"));
        assert!(matches("*", "anything at all"));
        // A `*` in the middle is not a wildcard; it is a character. Better a pattern that
        // matches nothing than one that silently matches the wrong thing.
        assert!(!matches("a.*.c", "a.b.c"));
    }

    #[test]
    fn several_hooks_on_one_tap_apply_in_the_order_they_were_attached() {
        clear();
        let _a = on("t", |_, x| Some(x + &v(&[1.0])));
        let _b = on("t", |_, x| Some(x.scale(10.0)));
        // (0 + 1) * 10, not 0 * 10 + 1.
        assert_eq!(tap("t", &v(&[0.0])).value().to_vec(), vec![10.0]);
    }

    #[test]
    fn record_collects_every_matching_tap_in_order() {
        clear();
        let (_h, log) = record("block.*");
        tap("block.0.resid", &v(&[1.0]));
        tap("embed", &v(&[99.0])); // does not match
        tap("block.1.resid", &v(&[2.0]));
        let log = log.borrow();
        assert_eq!(log.len(), 2);
        assert_eq!(log[0].0, "block.0.resid");
        assert_eq!(log[1].0, "block.1.resid");
        assert_eq!(log[1].1.to_vec(), vec![2.0]);
    }

    #[test]
    fn a_watcher_cannot_change_anything() {
        clear();
        let (_h, _log) = record("*");
        assert_eq!(tap("t", &v(&[3.0])).value().to_vec(), vec![3.0]);
    }

    #[test]
    #[should_panic(expected = "the shape of the computation")]
    fn a_hook_that_changes_the_shape_is_a_bug_and_says_so() {
        clear();
        let _h = on("t", |_, _| Some(v(&[1.0, 2.0, 3.0])));
        tap("t", &v(&[0.0]));
    }

    #[test]
    fn a_hook_can_attach_another_hook_without_deadlocking() {
        // The borrow has to be released before a hook is called, or this panics at runtime.
        clear();
        let _h = on("t", |_, x| {
            let _inner = watch("never matches anything", |_, _| {});
            Some(x.scale(3.0))
        });
        assert_eq!(tap("t", &v(&[2.0])).value().to_vec(), vec![6.0]);
    }

    #[test]
    fn a_hook_is_part_of_the_graph_so_gradients_flow_through_it() {
        clear();
        let p = Var::param(Tensor::from_vec(vec![3.0], &[1]));
        let _h = on("t", |_, x| Some(x.scale(2.0)));
        // loss = (2p)^2, so d/dp = 8p = 24.
        tap("t", &p).powf(2.0).sum().backward();
        let g = p.grad().expect("a gradient").to_vec();
        assert!((g[0] - 24.0).abs() < 1e-5, "{g:?}");
    }
}
