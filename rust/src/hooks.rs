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
//! path is: **one thread-local read of a `bool`, and return the input.** No allocation in `tap`
//! itself, no name comparison, no `Vec` walk, no autograd node — and the names the model passes
//! are built once when the model is, not formatted on every pass. `examples/hooks.rs` measures what that costs
//! against a build with the taps removed; the figure is in `rust/README.md` beside the command.
//!
//! # Names
//!
//! Taps are named with dots. A GPT fires `embed`, `block.<i>.in`, `block.<i>.attn`,
//! `block.<i>.mlp`, `block.<i>.out`, `final_norm` and `logits`. A pattern can end in `*`, which matches any
//! suffix, so `block.*` catches every block and `*` catches everything. That is the whole
//! matching language: no regex, no dependency, and nothing to learn.
//!
//! # One thing to know before using a wide pattern to *modify*
//!
//! `block.<i>.out` and `block.<i+1>.in` are the **same tensor**, fired back to back — which is
//! how you can tell the taps are really on the residual stream, and there is a test asserting
//! the two are bit-identical. For reading that is free. For modifying it means a hook on `"*"`
//! or `"block.*"` applies itself **twice at every block boundary**, so a dial swept on a wide
//! pattern moves twice as far as its coefficient says. Name the single tap you mean.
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
///
/// Deliberately **not `Send`**. The ids come from a thread-local counter, so thread A and thread
/// B both hand out id 0; a guard moved to another thread and dropped there would detach *that*
/// thread's hook and leave its own attached for ever, with nothing to detach it. That silently
/// breaks both of the things this module promises by name — that hooks are per thread, and that
/// a hook cannot be left attached by accident — so the type system refuses the move:
///
/// ```compile_fail
/// let h = burst::hooks::on("anywhere", |_, _| None);
/// std::thread::spawn(move || drop(h)); // Attached is not Send, so this does not compile
/// ```
pub struct Attached {
    id: u64,
    /// A raw pointer is not `Send`, and holding one makes `Attached` not `Send` either. Zero
    /// bytes at runtime.
    _not_send: std::marker::PhantomData<*const ()>,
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
    HOOKS.with(|h| {
        h.borrow_mut().push(Entry {
            id,
            pattern: pattern.into(),
            change,
        })
    });
    ANY.with(|a| a.set(true));
    Attached {
        id,
        _not_send: std::marker::PhantomData,
    }
}

/// Change what the model sees at every tap matching `pattern`. Return `None` to leave it alone.
///
/// ```no_run
/// # use burst::{hooks, autograd::Var};
/// # let steering = Var::constant(burst::tensor::Tensor::zeros(&[4]));
/// // A steering vector: one direction, one coefficient, reversible by dropping `_dial`.
/// // `block.1.out` is a real tap name; see the list in the crate README. Copying a name that
/// // does not exist gives you a hook that silently never fires, which is why these are real.
/// let _dial = hooks::on("block.1.out", move |_name, x| Some(x + &steering.scale(0.8)));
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
/// pattern for a long run; streaming a long one to disk instead is a separate job and does not
/// live here yet.
///
/// **Do not hold a borrow of the log across a forward pass.** The watcher takes
/// `borrow_mut()` to append, so `let seen = log.borrow(); model.loss(..)` panics with a
/// `BorrowMutError`. Read the log after the pass, or clone out of it.
pub fn record(pattern: impl Into<String>) -> (Attached, Recorded) {
    let into: Recorded = Rc::new(RefCell::new(Vec::new()));
    let sink = Rc::clone(&into);
    let attached = watch(pattern, move |name, x| {
        // A real copy. `Var::value()` hands back a `Tensor`, and `Tensor` is a view: cloning one
        // shares the underlying `Rc<RefCell<Vec<f32>>>`, so pushing it would record a window onto
        // storage that something else may later write through — and this function documents a
        // copy and is measured as one. Nothing in burst mutates an activation after the fact
        // today (every op allocates), so no test failed; the guarantee was simply false.
        let v = x.value();
        sink.borrow_mut()
            .push((name.to_string(), Tensor::from_vec(v.to_vec(), v.shape())));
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

/// The tap names for one block, built once rather than formatted on every forward pass.
///
/// `format!` costs about 17 ns and an allocation; a tap costs about 0.7. Building the names per
/// pass would have made the tap 25 times its own cost, and would have made this module's claim
/// of "no allocation" untrue of the only path that matters — the one the model takes.
#[derive(Clone, Debug)]
pub struct BlockTaps {
    pub input: String,
    pub attn: String,
    pub mlp: String,
    pub out: String,
}

impl BlockTaps {
    /// The names for block `i`: `block.<i>.in`, `.attn`, `.mlp`, `.out`.
    pub fn numbered(i: usize) -> BlockTaps {
        BlockTaps {
            input: format!("block.{i}.in"),
            attn: format!("block.{i}.attn"),
            mlp: format!("block.{i}.mlp"),
            out: format!("block.{i}.out"),
        }
    }

    /// Unnumbered names, for a block being driven on its own. Two blocks driven this way would
    /// both report `attn`, so use [`BlockTaps::numbered`] for anything with more than one.
    ///
    /// Built once and shared. Returning a fresh one each call would have put four allocations
    /// back on a forward path, which is the exact mistake the rest of this type exists to undo —
    /// and a review caught it being reintroduced here.
    pub fn bare() -> &'static BlockTaps {
        static BARE: std::sync::OnceLock<BlockTaps> = std::sync::OnceLock::new();
        BARE.get_or_init(|| BlockTaps {
            input: "in".into(),
            attn: "attn".into(),
            mlp: "mlp".into(),
            out: "out".into(),
        })
    }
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

thread_local! {
    /// How deep inside a hook we are. A hook that runs a forward pass re-enters its own tap, and
    /// without this that recurses until the stack runs out — a plausible thing to write, too:
    /// "compare this activation against the same model's baseline" is a natural watcher.
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// How many hooks deep this thread currently is. 0 outside a hook.
pub fn depth() -> u32 {
    DEPTH.with(|d| d.get())
}

/// Deeper than any sane nesting, and shallow enough to stop long before the stack does.
const MAX_DEPTH: u32 = 16;

/// Puts the depth back however the hook returns, panic included.
struct Deeper;

impl Drop for Deeper {
    fn drop(&mut self) {
        DEPTH.with(|d| d.set(d.get() - 1));
    }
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
    // Stop runaway recursion with a message, rather than a stack overflow with none. A hook
    // that runs a forward pass re-enters the tap it is attached to; one level of that is a
    // reasonable thing to want, sixteen is a bug.
    let here = DEPTH.with(|d| {
        let n = d.get() + 1;
        d.set(n);
        n
    });
    let _deeper = Deeper;
    assert!(
        here <= MAX_DEPTH,
        "a hook on tap {name:?} is {here} hooks deep. A hook that runs a forward pass re-enters \
         its own tap; give it a narrower pattern, or check hooks::depth() inside it and do the \
         plain thing at the top level"
    );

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
        assert_eq!(
            Digest::of_f32(&out.value().to_vec()),
            Digest::of_f32(&x.value().to_vec())
        );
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
    fn record_takes_a_real_copy_not_a_view_of_the_same_storage() {
        // `Var::value()` hands back a `Tensor`, and a `Tensor` is a view: cloning one shares the
        // storage behind it. Pushing that would record a window onto memory something else can
        // still write through, while this function documents a copy and is measured as one.
        // Nothing in burst mutates an activation after the fact today, so no other test failed —
        // the guarantee was just false.
        clear();
        let source = Tensor::from_vec(vec![1.0, 2.0], &[2]);
        let (_h, log) = record("t");
        tap("t", &Var::constant(source.clone()));
        source.set(&[0], 999.0); // write through the original
        assert_eq!(
            log.borrow()[0].1.to_vec(),
            vec![1.0, 2.0],
            "the recorded tensor changed when the source did, so it was a view and not a copy"
        );
        clear();
    }

    #[test]
    fn a_hook_on_a_tap_that_does_not_exist_never_fires() {
        // The docs warn that a copied name which is not a real tap gives you a hook that silently
        // does nothing. Worth pinning, since "nothing to learn" is the selling point.
        clear();
        let fired = std::rc::Rc::new(std::cell::Cell::new(false));
        let saw = std::rc::Rc::clone(&fired);
        let _h = on("block.1.resid", move |_, _| {
            saw.set(true);
            None
        });
        tap("block.1.out", &v(&[1.0]));
        assert!(!fired.get(), "a hook on a nonexistent name fired");
        clear();
    }

    #[test]
    fn exactly_max_depth_is_allowed_and_one_more_is_not() {
        // The boundary, so the guard is off by nobody's one.
        clear();
        let _h = on("t", |name, x| {
            if depth() < MAX_DEPTH {
                let _ = tap(name, x);
            }
            None
        });
        tap("t", &v(&[1.0])); // walks down to exactly MAX_DEPTH and stops on its own
        clear();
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
    fn a_hook_that_drops_another_hook_stops_it_firing() {
        // The non-obvious half of the Rc refactor. The hooks for a tap are lifted out of the list
        // before any of them is called, so a hook dropped by an earlier hook is still held alive
        // by its Rc — but it must not fire, because its guard is gone. That is what the
        // `still_attached` check in tap_slow is for, and it had no test.
        clear();
        // Hooks fire in attachment order, so the one doing the dropping has to be attached first
        // — otherwise its victim has already run by the time it drops it. (The first version of
        // this test had them the other way round and measured 200.0 instead of 2.0, which is the
        // victim firing before the dropper, not the skip failing.)
        let slot: std::rc::Rc<std::cell::RefCell<Option<Attached>>> = std::rc::Rc::new(std::cell::RefCell::new(None));
        let to_drop = std::rc::Rc::clone(&slot);
        let _dropper = on("t", move |_, x| {
            drop(to_drop.borrow_mut().take()); // detach the later hook from inside this one
            Some(x.scale(2.0))
        });

        let fired = std::rc::Rc::new(std::cell::Cell::new(false));
        let saw = std::rc::Rc::clone(&fired);
        *slot.borrow_mut() = Some(on("t", move |_, x| {
            saw.set(true);
            Some(x.scale(100.0))
        }));

        let out = tap("t", &v(&[1.0]));
        assert_eq!(out.value().to_vec(), vec![2.0], "the dropped hook fired anyway");
        assert!(!fired.get(), "the dropped hook ran");
    }

    #[test]
    fn a_hook_can_clear_every_hook_from_inside_itself() {
        clear();
        let _h = on("t", |_, x| {
            clear(); // including this one
            Some(x.scale(5.0))
        });
        assert_eq!(tap("t", &v(&[2.0])).value().to_vec(), vec![10.0]);
        assert!(!any(), "clear() from inside a hook left the fast path slow");
    }

    #[test]
    fn a_runaway_recursive_hook_is_stopped_with_a_message() {
        // A hook that runs a forward pass re-enters its own tap. Without a guard that recurses
        // until the stack runs out, which gives you a crash with no explanation; "compare this
        // activation against the same model's baseline" is a natural thing to write, so this is
        // a footgun worth a named panic.
        clear();
        let _h = on("t", |name, x| {
            let _ = tap(name, x); // straight back into itself
            None
        });
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tap("t", &v(&[1.0]));
        }));
        clear();
        let msg = caught.expect_err("a hook that re-enters itself should be stopped");
        let text = msg
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| msg.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        assert!(text.contains("hooks deep"), "unhelpful panic: {text}");
    }

    #[test]
    fn the_depth_counter_goes_back_down_even_when_a_hook_panics() {
        clear();
        {
            let _h = on("t", |_, _| panic!("a hook that blows up"));
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tap("t", &v(&[1.0]));
            }));
        }
        clear();
        assert_eq!(depth(), 0, "a panicking hook left the depth counter raised");
    }

    #[test]
    fn one_level_of_nesting_is_fine() {
        // The guard must stop runaway recursion without forbidding a hook that taps something
        // else, which is a reasonable thing to do.
        clear();
        let _outer = on("outer", |_, x| Some(tap("inner", x).scale(2.0)));
        let _inner = on("inner", |_, x| Some(x.scale(3.0)));
        assert_eq!(tap("outer", &v(&[1.0])).value().to_vec(), vec![6.0]);
        clear();
    }

    #[test]
    fn bare_tap_names_are_one_shared_instance() {
        // They used to be built fresh on every call, which put four allocations back on a forward
        // path — the exact mistake BlockTaps exists to undo.
        let a = BlockTaps::bare();
        let b = BlockTaps::bare();
        assert!(std::ptr::eq(a, b), "bare() allocated a second time");
    }

    #[test]
    fn block_tap_names_are_built_once_and_are_the_documented_ones() {
        let t = BlockTaps::numbered(3);
        assert_eq!((t.input.as_str(), t.attn.as_str()), ("block.3.in", "block.3.attn"));
        assert_eq!((t.mlp.as_str(), t.out.as_str()), ("block.3.mlp", "block.3.out"));
        let bare = BlockTaps::bare();
        assert_eq!((bare.input.as_str(), bare.out.as_str()), ("in", "out"));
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
