//! Pins the **acquisition surface**: how this crate can come to hold a Metal device at all, so
//! that every way in funnels its failures through `device::gpu_unavailable`.
//!
//! # What two earlier versions of this guard got wrong
//!
//! The first scanned for calls to `device::gpu_available()`. That was unsound because
//! `gpu_available()` is one of three routes to a device; it covered three files out of eight while
//! its headline read as though it covered every GPU test.
//!
//! The second counted call sites of `MTLCreateSystemDefaultDevice` and claimed that *"counting its
//! call sites enumerates the routes"*. **That claim was also false, and was broken two ways:** a
//! constructor built on `MTLCopyAllDevices()`, declared in its own `#[link]` block, returned a
//! working device while the guard stayed green; and `use crate::metal::MTLCreateSystemDefaultDevice
//! as make_device;` evaded the matcher entirely, because neither line contains the call spelling.
//! A guard that reads as an enumeration while one spelling of one entry point is all it sees is the
//! same defect as the first, one level out.
//!
//! # What this version actually checks, and what it does not
//!
//! Three things, each naming a different way the surface could grow:
//!
//! 1. **The declarations.** Every `extern` declaration in `src` whose symbol starts with `MTL` --
//!    Apple's prefix for Metal's C entry points -- must be exactly `MTLCreateSystemDefaultDevice`.
//!    A new entry point such as `MTLCopyAllDevices` is a new declaration and fails here, wherever
//!    its `#[link]` block is or is not.
//! 2. **The mentions.** No file outside [`CALLERS`] may name that symbol in code at all, which is
//!    what catches an aliased `use ... as ...` and a function pointer bound to another name.
//! 3. **The calls.** Within [`CALLERS`], the number of call sites is pinned, so a second
//!    unguarded constructor inside an existing file changes a count.
//!
//! **It is not a proof.** A source scanner cannot be one. The residual hole worth naming: a device
//! obtained through Objective-C message sends against a class, rather than through a C entry point,
//! would be invisible to all three checks -- `objc_msgSend` and `objc_getClass` are already declared
//! here for every other Metal call the crate makes. What the checks buy is that the *documented*
//! ways in are enumerated and that growing them is noisy, not that growing them is impossible.
//!
//! Checkable by hand, and verified to return exactly the declaration plus the two call sites:
//!
//! ```text
//! grep -rn 'MTLCreateSystemDefaultDevice' rust/src
//! ```

use std::path::{Path, PathBuf};

/// Files allowed to obtain a Metal device, and how many times each may do so.
const CALLERS: &[(&str, usize)] = &[("src/metal.rs", 1), ("src/resident.rs", 1)];

/// The one Metal C entry point this crate is allowed to declare.
const ENTRY_POINT: &str = "MTLCreateSystemDefaultDevice";

fn repo_file(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn source_files() -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("reading {dir:?}: {e}"));
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
    let mut out = Vec::new();
    walk(&repo_file("src"), &mut out);
    out.sort();
    out
}

fn rel(path: &Path) -> String {
    path.strip_prefix(repo_file(""))
        .unwrap_or(path)
        .to_string_lossy()
        .into_owned()
}

/// Strip line comments, block comments and string literals, so what is left is code.
///
/// The previous detector stripped only `//`, so a block comment or a string holding the symbol
/// counted as a call. That direction was safe -- a false positive is a noisy failure -- but the
/// test named after telling code from prose did not test either of those cases.
fn code_only(text: &str) -> String {
    // Byte-wise on purpose. Every delimiter here is ASCII, and in code mode every byte is copied
    // verbatim, so multi-byte characters survive intact -- an earlier version sliced `&text[i..i+2]`
    // to peek ahead and panicked on the em-dashes in this crate's own comments.
    let b = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(b.len());
    let (mut i, mut in_block, mut in_str) = (0usize, false, false);
    let peek2 = |i: usize, x: u8, y: u8| i + 1 < b.len() && b[i] == x && b[i + 1] == y;
    while i < b.len() {
        if in_block {
            if peek2(i, b'*', b'/') {
                in_block = false;
                i += 2;
            } else {
                if b[i] == b'\n' {
                    out.push(b'\n');
                }
                i += 1;
            }
        } else if in_str {
            if b[i] == b'\\' {
                i += 2;
            } else {
                if b[i] == b'"' {
                    in_str = false;
                }
                i += 1;
            }
        } else if peek2(i, b'/', b'*') {
            in_block = true;
            i += 2;
        } else if peek2(i, b'/', b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if b[i] == b'"' {
            in_str = true;
            i += 1;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).expect("code mode copies whole byte sequences")
}

/// Symbols starting with `MTL` declared as `extern` functions anywhere in the text.
fn declared_metal_symbols(code: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in code.lines() {
        let Some(at) = line.find("fn ") else { continue };
        let rest = line[at + 3..].trim_start();
        let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
        if name.starts_with("MTL") {
            out.push(name);
        }
    }
    out
}

fn call_count(code: &str) -> usize {
    code.lines()
        .filter(|l| l.contains(&format!("{ENTRY_POINT}(")))
        // `fn MTLCreateSystemDefaultDevice() -> Id;` declares it; it does not call it.
        .filter(|l| !l.contains(&format!("fn {ENTRY_POINT}")))
        .count()
}

#[test]
fn the_only_metal_entry_point_declared_is_the_one_that_is_gated() {
    // Check 1. This is what the `MTLCopyAllDevices` evasion trips: a second entry point is a second
    // declaration, whatever `#[link]` block it sits in or omits.
    let mut found: Vec<(String, String)> = Vec::new();
    for path in source_files() {
        for sym in declared_metal_symbols(&code_only(&std::fs::read_to_string(&path).expect("read"))) {
            found.push((rel(&path), sym));
        }
    }
    assert_eq!(
        found,
        vec![("src/metal.rs".to_string(), ENTRY_POINT.to_string())],
        "the set of Metal C entry points this crate declares has changed. Every one of them can \
         produce a device, so every one must funnel its failures through device::gpu_unavailable."
    );
}

#[test]
fn no_file_outside_the_known_callers_names_the_entry_point_in_code() {
    // Check 2. This is what the aliased-import evasion trips: `use ... as make_device;` names the
    // symbol even though no line contains the call spelling.
    let allowed: Vec<&str> = CALLERS.iter().map(|(f, _)| *f).collect();
    let mut offenders = Vec::new();
    for path in source_files() {
        let r = rel(&path);
        if allowed.contains(&r.as_str()) {
            continue;
        }
        let code = code_only(&std::fs::read_to_string(&path).expect("read"));
        for (i, line) in code.lines().enumerate() {
            if line.contains(ENTRY_POINT) {
                offenders.push(format!("{r}:{}: {}", i + 1, line.trim()));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "these name {ENTRY_POINT} in code outside the known callers, so they may reach a device \
         without going through device::gpu_unavailable:\n  {}",
        offenders.join("\n  ")
    );
}

#[test]
fn the_known_callers_obtain_a_device_exactly_as_often_as_expected() {
    // Check 3, plus the thing that makes the whole gate work: each of them consults the one
    // decision.
    for (file, want) in CALLERS {
        let text = std::fs::read_to_string(repo_file(file)).expect("read");
        assert_eq!(
            call_count(&code_only(&text)),
            *want,
            "{file} obtains a Metal device a different number of times than expected"
        );
        assert!(
            text.contains("gpu_unavailable"),
            "{file} obtains a Metal device but never consults device::gpu_unavailable, so a run \
             promised a GPU would skip here and pass"
        );
    }
}

#[test]
fn the_detector_tells_code_from_declarations_prose_and_strings() {
    // The destructive experiment on the detector itself, including the two cases the previous
    // version claimed and did not cover.
    assert_eq!(call_count(&code_only("let d = MTLCreateSystemDefaultDevice();\n")), 1);
    assert_eq!(
        call_count(&code_only("    pub(crate) fn MTLCreateSystemDefaultDevice() -> Id;\n")),
        0,
        "counted the extern declaration as a call"
    );
    assert_eq!(
        call_count(&code_only("// see MTLCreateSystemDefaultDevice() for the one route\n")),
        0,
        "counted a line comment as a call"
    );
    assert_eq!(
        call_count(&code_only("/* MTLCreateSystemDefaultDevice() is the only entry */\n")),
        0,
        "counted a block comment as a call"
    );
    assert_eq!(
        call_count(&code_only("let s = \"MTLCreateSystemDefaultDevice()\";\n")),
        0,
        "counted a string literal as a call"
    );
    assert_eq!(
        call_count(&code_only(
            "let d = other(); // unlike MTLCreateSystemDefaultDevice()\n"
        )),
        0,
        "a mention in a trailing comment is not a call"
    );
    assert_eq!(
        call_count(&code_only(
            "let d = MTLCreateSystemDefaultDevice(); // the only route\n"
        )),
        1,
        "a trailing comment hid a real call"
    );

    // And the two evasions that failed the previous guard now register.
    assert_eq!(
        declared_metal_symbols(&code_only("    pub(crate) fn MTLCopyAllDevices() -> Id;\n")),
        vec!["MTLCopyAllDevices".to_string()],
        "a second Metal entry point must be visible as a declaration"
    );
    let aliased = code_only("use crate::metal::MTLCreateSystemDefaultDevice as make_device;\n");
    assert!(
        aliased.contains(ENTRY_POINT),
        "an aliased import must still read as naming the symbol"
    );
}
