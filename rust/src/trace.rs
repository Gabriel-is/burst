//! Tracing: a flight recorder for training runs, in blackbox's file format.
//!
//! A trace is a log of what a run did, written as it happens, small enough to keep and
//! exact enough to point at. It uses the format of `blackbox` (in the scrub repo, see its
//! `FORMAT.md`), so blackbox's reader and its MCP tools can read burst's runs: "what happened
//! around this point", "everything under this run", "which claims has nobody checked".
//!
//! The format in plain words:
//! - **Events.** Each event has a kind (`span.start`, `train.eval`, ...), a sequence number
//!   (`seq`, counting up from 1 in each run), a time in microseconds since the run started, and
//!   some named fields. A field is null, true/false, a whole number, a decimal number, or text.
//! - **Small on disk.** Numbers are varints (7 bits a byte, so small numbers take one byte).
//!   seq and time are stored as the change since the last event, zigzagged so a small negative
//!   change stays small too. Names and short repeated text are *interned*: written once with an
//!   id, then referred to by the id. A decimal that is exactly a 32-bit float takes 4 bytes,
//!   not 8.
//! - **Segments.** The events go into files of about 2 MB (`bb-<session>-0001.bbx`, `-0002`,
//!   ...). Each starts with `BBX1` and a header event (app, session, where seq and time start),
//!   and its own intern table, so any one segment reads on its own.
//! - **Codes.** Any event can be named by a short code like `0Q7KZA-04F3`: the run's random
//!   session id, the event's seq, and a check character that catches a misread character.
//!   Print one, and anyone can look that exact spot up later.
//! - **Spans, claims, verdicts.** A span is a stretch of work (a run, an evaluation); its start
//!   event's code is its id, and children name it as `parent`. A claim is "the run says X"; a
//!   verdict, written by whatever checks it, is "the check found Y", pointing at the claim.
//! - **Crash safe.** Every call hands its bytes straight to the operating system, so a crash
//!   loses nothing already written; a record torn in half by a crash is skipped on read.
//!
//! The byte layout matches blackbox's own writer exactly; `tests/trace.rs` checks that against
//! files blackbox wrote.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// A field's value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    /// Short text that repeats (names, ids, codes): interned.
    Str(String),
    /// One-off text: stored inline.
    Text(String),
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}
macro_rules! ints {
    ($($t:ty),*) => {$(impl From<$t> for Value { fn from(v: $t) -> Self { Value::Int(v as i64) } })*};
}
ints!(i32, i64, u32, u64, usize);
impl From<f32> for Value {
    fn from(v: f32) -> Self {
        Value::Float(v as f64)
    }
}
impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Value::Float(v)
    }
}
/// Up to 64 bytes is interned, longer is inline (blackbox's rule).
impl From<&str> for Value {
    fn from(v: &str) -> Self {
        if v.len() <= 64 {
            Value::Str(v.to_string())
        } else {
            Value::Text(v.to_string())
        }
    }
}
impl From<String> for Value {
    fn from(v: String) -> Self {
        Value::from(v.as_str())
    }
}
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Self {
        v.map_or(Value::Null, Into::into)
    }
}

// ---- the bytes ----

/// Map signed to unsigned so small negatives stay small: 0, -1, 1, -2 -> 0, 1, 2, 3.
pub fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

/// Unsigned LEB128: 7 bits a byte, low bits first, the top bit set when more follow.
pub fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

/// A value's tag and payload. `id` is the string's id when the value is interned.
fn put_value(out: &mut Vec<u8>, v: &Value, id: Option<u64>) {
    match (v, id) {
        (_, Some(id)) => {
            out.push(5);
            put_varint(out, id);
        }
        (Value::Null, _) => out.push(0),
        (Value::Bool(false), _) => out.push(1),
        (Value::Bool(true), _) => out.push(2),
        (Value::Int(i), _) => {
            out.push(3);
            put_varint(out, zigzag(*i));
        }
        // Exactly a float32 (most training numbers): 4 bytes instead of 8.
        (Value::Float(f), _) if (*f as f32) as f64 == *f || f.is_nan() => {
            out.push(7);
            out.extend_from_slice(&(*f as f32).to_le_bytes());
        }
        (Value::Float(f), _) => {
            out.push(4);
            out.extend_from_slice(&f.to_le_bytes());
        }
        (Value::Str(t) | Value::Text(t), _) => {
            out.push(6);
            put_varint(out, t.len() as u64);
            out.extend_from_slice(t.as_bytes());
        }
    }
}

/// FNV-1a, 64 bits: names blob files by their contents.
pub fn fnv64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ---- codes ----

/// Crockford base32: no I, L, O or U, so a code survives being read aloud or off a screenshot.
const ALPHA: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";

fn enc(mut v: u64, min: usize) -> String {
    let mut out = Vec::new();
    while v > 0 || out.len() < min {
        out.push(ALPHA[(v & 31) as usize]);
        v >>= 5;
    }
    out.reverse();
    String::from_utf8(out).unwrap()
}

fn val(c: char) -> Option<u64> {
    let c = match c.to_ascii_uppercase() {
        'O' => '0',
        'I' | 'L' => '1',
        c => c,
    };
    ALPHA.iter().position(|&a| a as char == c).map(|p| p as u64)
}

/// The check character: each character's value times its place (from 1), summed, mod 31.
fn check(s: &str) -> char {
    let sum: u64 = s
        .chars()
        .filter_map(val)
        .enumerate()
        .map(|(i, v)| (i as u64 + 1) * v)
        .sum();
    ALPHA[(sum % 31) as usize] as char
}

/// A session id as it appears in codes and file names (6 characters).
pub fn session_str(session: u32) -> String {
    enc(session as u64, 6)
}

/// The code for event `seq` of `session`: `SSSSSS-QQQC`.
pub fn format_code(session: u32, seq: u64) -> String {
    let body = format!("{}{}", session_str(session), enc(seq, 3));
    format!("{}-{}{}", &body[..6], &body[6..], check(&body))
}

/// Read a code back (any case, dashes and spaces ignored, O read as 0, I and L as 1).
/// None if it's malformed or the check character doesn't match.
pub fn parse_code(code: &str) -> Option<(u32, u64)> {
    let clean: String = code.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    if clean.len() < 10 {
        return None;
    }
    let (body, chk) = clean.split_at(clean.len() - 1);
    if ALPHA[val(chk.chars().next()?)? as usize] as char != check(body) {
        return None;
    }
    let digits: Vec<u64> = body.chars().map(val).collect::<Option<_>>()?;
    let num = |d: &[u64]| d.iter().fold(0u64, |a, &v| (a << 5) | v);
    Some((num(&digits[..6]) as u32, num(&digits[6..])))
}

// ---- the writer ----

struct Segment {
    path: PathBuf,
    file: File,
    bytes: u64,
    strings: HashMap<String, u64>,
    last_seq: u64,
    last_us: u64,
}

impl Segment {
    /// Intern `text`; if it's new, its definition (tag 0) goes onto `out`.
    fn intern(&mut self, text: &str, out: &mut Vec<u8>) -> u64 {
        if let Some(&id) = self.strings.get(text) {
            return id;
        }
        let id = self.strings.len() as u64;
        self.strings.insert(text.to_string(), id);
        let mut d = vec![0u8];
        put_varint(&mut d, id);
        d.extend_from_slice(text.as_bytes());
        record(out, &d);
        id
    }

    /// One event record (after any string definitions it needs), handed to the OS at once.
    fn write_event(&mut self, seq: u64, us: u64, kind: &str, fields: &[(&str, Value)], fixed: bool) {
        let mut out = Vec::with_capacity(64);
        let kid = self.intern(kind, &mut out);
        let mut f = Vec::with_capacity(fields.len());
        for (k, v) in fields {
            let key = self.intern(k, &mut out);
            // The header's strings are inline; everywhere else a Str is interned.
            let id = match v {
                Value::Str(t) if !fixed => Some(self.intern(t, &mut out)),
                _ => None,
            };
            f.push((key, v, id));
        }
        let mut body = vec![1u8];
        put_varint(&mut body, zigzag(seq as i64 - self.last_seq as i64));
        put_varint(&mut body, zigzag(us as i64 - self.last_us as i64));
        put_varint(&mut body, kid);
        put_varint(&mut body, f.len() as u64);
        for (k, v, id) in f {
            put_varint(&mut body, k);
            put_value(&mut body, v, id);
        }
        record(&mut out, &body);
        self.last_seq = seq;
        self.last_us = us;
        self.write(&out);
    }

    fn write(&mut self, bytes: &[u8]) {
        let _ = self.file.write_all(bytes);
        self.bytes += bytes.len() as u64;
    }
}

fn record(out: &mut Vec<u8>, body: &[u8]) {
    put_varint(out, body.len() as u64);
    out.extend_from_slice(body);
}

enum Clock {
    /// Microseconds since this instant.
    Real(Instant),
    /// Set by hand with [`Trace::at`] (replays and tests).
    Manual(u64),
}

/// A trace being written. Every call writes straight to disk.
pub struct Trace {
    dir: PathBuf,
    app: String,
    version: String,
    session: u32,
    unix_ms: u64,
    clock: Clock,
    seq: u64,
    segments: u32,
    seg: Option<Segment>,
    last_snapshot: String,
    anchor: Instant,
    alive: Option<Arc<AtomicBool>>,
    /// Start a new segment file past this many bytes (2 MB).
    pub segment_bytes: u64,
    /// Delete other runs' oldest segments past this many bytes in the folder (24 MB), never a
    /// live run's or one holding a mark from the last 14 days. `u64::MAX` keeps everything.
    pub cap_bytes: u64,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn new_session() -> u32 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0),
    );
    h.write_u32(std::process::id());
    (h.finish() & 0x3FFF_FFFF) as u32
}

impl Trace {
    /// Start a trace in `dir` with a new random session id and the real clock. A heartbeat
    /// file (`bb-<session>.alive`) is touched every 5 s while it's open, so other writers
    /// sharing the folder don't prune this run, and removed when it's dropped.
    pub fn open(dir: impl Into<PathBuf>, app: &str, version: &str) -> std::io::Result<Trace> {
        let mut t = Trace::replay(dir, app, version, new_session(), now_ms())?;
        t.clock = Clock::Real(Instant::now());
        let stop = Arc::new(AtomicBool::new(false));
        let (alive, flag) = (t.dir.join(format!("bb-{}.alive", session_str(t.session))), stop.clone());
        fs::write(&alive, b"")?;
        std::thread::Builder::new()
            .name("trace-heartbeat".into())
            .spawn(move || {
                while !flag.load(Ordering::Relaxed) {
                    let _ = fs::write(&alive, b"");
                    for _ in 0..50 {
                        std::thread::sleep(Duration::from_millis(100));
                        if flag.load(Ordering::Relaxed) {
                            break;
                        }
                    }
                }
                let _ = fs::remove_file(&alive);
            })?;
        t.alive = Some(stop);
        Ok(t)
    }

    /// A trace with a given session, start time and a hand-set clock ([`Trace::at`]): no
    /// heartbeat, no automatic `bb.clock`. For replaying a run's exact bytes and for tests.
    pub fn replay(
        dir: impl Into<PathBuf>,
        app: &str,
        version: &str,
        session: u32,
        unix_ms: u64,
    ) -> std::io::Result<Trace> {
        let dir = dir.into();
        fs::create_dir_all(&dir)?;
        Ok(Trace {
            dir,
            app: app.into(),
            version: version.into(),
            session: session & 0x3FFF_FFFF,
            unix_ms,
            clock: Clock::Manual(0),
            seq: 0,
            segments: 0,
            seg: None,
            last_snapshot: String::new(),
            anchor: Instant::now(),
            alive: None,
            segment_bytes: 2 << 20,
            cap_bytes: 24 << 20,
        })
    }

    /// Set the hand-set clock (microseconds since the start). Does nothing on the real clock.
    pub fn at(&mut self, us: u64) {
        if let Clock::Manual(t) = &mut self.clock {
            *t = us;
        }
    }

    fn now_us(&self) -> u64 {
        match &self.clock {
            Clock::Real(t) => t.elapsed().as_micros() as u64,
            Clock::Manual(us) => *us,
        }
    }

    /// The last event's seq (0 before the first).
    pub fn seq(&self) -> u64 {
        self.seq
    }

    pub fn session(&self) -> u32 {
        self.session
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The code for event `seq` of this run.
    pub fn code(&self, seq: u64) -> String {
        format_code(self.session, seq)
    }

    /// Make sure there's a segment with room; start a new one (with its header) if not.
    fn segment(&mut self, seq: u64, us: u64) -> Option<&mut Segment> {
        if self.seg.as_ref().is_none_or(|s| s.bytes >= self.segment_bytes) {
            self.seg = None;
            self.segments += 1;
            self.seg = self.open_segment(seq, us);
            prune(&self.dir, self.cap_bytes, self.session);
            self.last_snapshot.clear(); // every segment carries its own state
        }
        self.seg.as_mut()
    }

    fn open_segment(&self, seq: u64, us: u64) -> Option<Segment> {
        let path = self
            .dir
            .join(format!("bb-{}-{:04}.bbx", session_str(self.session), self.segments));
        let file = File::create(&path).ok()?;
        let start = seq.saturating_sub(1);
        let mut s = Segment {
            path,
            file,
            bytes: 0,
            strings: HashMap::new(),
            last_seq: start,
            last_us: us,
        };
        s.write(b"BBX1");
        let header = [
            ("app", Value::Str(self.app.clone())),
            ("version", Value::Str(self.version.clone())),
            ("session", Value::Int(self.session as i64)),
            ("segment", Value::Int(self.segments as i64)),
            ("start_seq", Value::Int(start as i64)),
            ("start_us", Value::Int(us as i64)),
            ("unix_ms", Value::Int(self.unix_ms as i64)),
        ];
        // Both deltas are 0: the header carries the absolute values.
        s.write_event(start, us, "bb.segment", &header, true);
        Some(s)
    }

    /// Record one event. Returns its seq.
    pub fn event(&mut self, kind: &str, fields: &[(&str, Value)]) -> u64 {
        self.seq += 1;
        let (seq, us) = (self.seq, self.now_us());
        if let Some(s) = self.segment(seq, us) {
            if kind == "bb.mark" {
                let _ = fs::write(s.path.with_extension("keep"), b"");
            }
            s.write_event(seq, us, kind, fields, false);
        }
        // A wall-clock anchor about once a minute: the monotonic clock drifts over sleep.
        if matches!(self.clock, Clock::Real(_)) && self.anchor.elapsed() >= Duration::from_secs(60) {
            self.anchor = Instant::now();
            self.clock(now_ms());
        }
        seq
    }

    /// A wall-clock anchor (`bb.clock`): readers re-base displayed times on it.
    pub fn clock(&mut self, unix_ms: u64) -> u64 {
        self.event("bb.clock", &[("unix_ms", Value::Int(unix_ms as i64))])
    }

    /// The whole state as JSON text. Skipped (the seq still counts) if it's the same as the
    /// last one written in this segment. Returns its seq.
    pub fn snapshot(&mut self, json: &str) -> u64 {
        self.seq += 1;
        let (seq, us) = (self.seq, self.now_us());
        if self.segment(seq, us).is_none() || json == self.last_snapshot {
            return seq;
        }
        let s = self.seg.as_mut().unwrap();
        let mut body = vec![2u8];
        put_varint(&mut body, zigzag(seq as i64 - s.last_seq as i64));
        put_varint(&mut body, zigzag(us as i64 - s.last_us as i64));
        body.extend_from_slice(json.as_bytes());
        let mut out = Vec::new();
        record(&mut out, &body);
        s.last_seq = seq;
        s.last_us = us;
        s.write(&out);
        self.last_snapshot = json.to_string();
        seq
    }

    /// A point someone may come back to: its segment gets a `.keep` file. Returns its code.
    pub fn mark(&mut self, why: &str) -> String {
        let seq = self.event("bb.mark", &[("why", Value::from(why))]);
        self.code(seq)
    }

    /// Open a span (a run, an evaluation). Put what makes it reproducible (seed, commit,
    /// config) in `fields`. Returns its code: the parent for nested spans.
    pub fn span_start(&mut self, name: &str, parent: Option<&str>, fields: &[(&str, Value)]) -> String {
        let mut f = vec![("name", Value::from(name))];
        if let Some(p) = parent {
            f.push(("parent", Value::Str(p.to_string())));
        }
        f.extend(fields.iter().cloned());
        let seq = self.event("span.start", &f);
        self.code(seq)
    }

    /// Close a span, with any results in `fields`.
    pub fn span_end(&mut self, span: &str, fields: &[(&str, Value)]) {
        let mut f = vec![("span", Value::Str(span.to_string()))];
        f.extend(fields.iter().cloned());
        self.event("span.end", &f);
    }

    /// "The run says X." Returns its code, for a checker to answer with [`Trace::verdict`].
    pub fn claim(&mut self, span: Option<&str>, text: &str, value: Value) -> String {
        let mut f = vec![("text", Value::Text(text.to_string())), ("value", value)];
        if let Some(s) = span {
            f.push(("span", Value::Str(s.to_string())));
        }
        let seq = self.event("claim", &f);
        self.code(seq)
    }

    /// "The check found Y": `of` is the claim's code, `evidence` the code that shows it.
    pub fn verdict(&mut self, of: &str, ok: bool, evidence: Option<&str>, note: &str) -> String {
        let mut f = vec![("of", Value::Str(of.to_string())), ("ok", Value::Bool(ok))];
        if let Some(e) = evidence {
            f.push(("evidence", Value::Str(e.to_string())));
        }
        if !note.is_empty() {
            f.push(("note", Value::Text(note.to_string())));
        }
        let seq = self.event("verdict", &f);
        self.code(seq)
    }

    /// Numbers at one step (`train.eval {step, loss, ...}`), tied to a span. Returns its seq.
    pub fn metric(&mut self, kind: &str, span: &str, step: u64, values: &[(&str, f64)]) -> u64 {
        let mut f = vec![
            ("span", Value::Str(span.to_string())),
            ("step", Value::Int(step as i64)),
        ];
        f.extend(values.iter().map(|&(k, v)| (k, Value::Float(v))));
        self.event(kind, &f)
    }

    /// Lesson 13's profiler rows, one `profile.op` event each (seconds).
    pub fn profile(&mut self, span: &str, rows: &[crate::profile::Row]) {
        for r in rows {
            self.event(
                "profile.op",
                &[
                    ("span", Value::Str(span.to_string())),
                    ("op", Value::from(r.name)),
                    ("calls", Value::Int(r.calls as i64)),
                    ("forward_s", Value::Float(r.forward)),
                    ("backward_s", Value::Float(r.backward)),
                ],
            );
        }
    }

    /// A big payload: up to 4 KB goes inline as `body`; past that it's saved once as
    /// `blobs/<hash>` and the fields are its name, length and first 512 bytes. Add the
    /// returned fields to an event.
    pub fn blob(&self, bytes: &[u8]) -> Vec<(&'static str, Value)> {
        if bytes.len() <= 4096 {
            return vec![("body", Value::Text(String::from_utf8_lossy(bytes).into_owned()))];
        }
        let name = format!("{:016x}", fnv64(bytes));
        let d = self.dir.join("blobs");
        let p = d.join(&name);
        if !p.exists() {
            let _ = fs::create_dir_all(&d);
            let _ = fs::write(&p, bytes);
        }
        let head = String::from_utf8_lossy(&bytes[..512]).into_owned();
        vec![
            ("blob", Value::Str(name)),
            ("len", Value::Int(bytes.len() as i64)),
            ("head", Value::Text(head)),
        ]
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        if let Some(stop) = &self.alive {
            stop.store(true, Ordering::Relaxed);
            // Remove it now too, in case the process exits before the thread wakes.
            let _ = fs::remove_file(self.dir.join(format!("bb-{}.alive", session_str(self.session))));
        }
    }
}

/// Keep the folder under `cap` bytes, oldest segments first, skipping this run, live runs
/// (heartbeat in the last 30 s) and segments with a `.keep` from the last 14 days.
fn prune(dir: &Path, cap: u64, me: u32) {
    let now = SystemTime::now();
    let age = |p: &Path| {
        fs::metadata(p)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| now.duration_since(t).ok())
    };
    let mine = format!("bb-{}-", session_str(me));
    let mut files: Vec<(SystemTime, u64, PathBuf)> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".bbx"))
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            Some((m.modified().ok()?, m.len(), e.path()))
        })
        .collect();
    files.sort();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    for (_, len, path) in files {
        if total <= cap {
            break;
        }
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let session = name.strip_prefix("bb-").and_then(|r| r.split('-').next()).unwrap_or("");
        let live = age(&dir.join(format!("bb-{session}.alive"))).is_some_and(|a| a < Duration::from_secs(30));
        let kept = age(&path.with_extension("keep")).is_some_and(|a| a < Duration::from_secs(14 * 86400));
        if name.starts_with(&mine) || live || kept {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            let _ = fs::remove_file(path.with_extension("keep"));
            total -= len;
        }
    }
}

// ---- for the examples ----

/// `--trace <dir>` (taken out of `args`) or the `BURST_TRACE` environment variable: open a
/// trace there. None (and no cost) when neither is given.
pub fn from_args(args: &mut Vec<String>) -> Option<Trace> {
    let dir = match args.iter().position(|a| a == "--trace") {
        Some(i) if i + 1 < args.len() => {
            let d = args.remove(i + 1);
            args.remove(i);
            d
        }
        _ => std::env::var("BURST_TRACE").ok().filter(|d| !d.is_empty())?,
    };
    match Trace::open(&dir, "burst", env!("CARGO_PKG_VERSION")) {
        Ok(t) => Some(t),
        Err(e) => {
            eprintln!("trace: can't write to {dir}: {e}");
            None
        }
    }
}

/// The git commit being run, with `-dirty` if tracked files have changed ("unknown" outside
/// a git checkout).
pub fn git_commit() -> String {
    let run = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    match run(&["rev-parse", "--short=12", "HEAD"]) {
        Some(c) if run(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty()) => {
            format!("{c}-dirty")
        }
        Some(c) => c,
        None => "unknown".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(v: u64) -> Vec<u8> {
        let mut b = Vec::new();
        put_varint(&mut b, v);
        b
    }

    #[test]
    fn varints_by_hand() {
        assert_eq!(varint(0), [0x00]);
        assert_eq!(varint(1), [0x01]);
        assert_eq!(varint(127), [0x7f]);
        // 128 = 1 0000000: low 7 bits 0 with the "more" bit, then 1.
        assert_eq!(varint(128), [0x80, 0x01]);
        // 300 = 10 0101100: 0101100 | 0x80 = 0xAC, then 0b10 = 2.
        assert_eq!(varint(300), [0xac, 0x02]);
        assert_eq!(varint(16_384), [0x80, 0x80, 0x01]);
        // 64 bits need 10 groups of 7; the last holds the single top bit.
        assert_eq!(
            varint(u64::MAX),
            [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]
        );
    }

    #[test]
    fn zigzag_by_hand() {
        assert_eq!([0, -1, 1, -2, 2, -64, 64].map(zigzag), [0, 1, 2, 3, 4, 127, 128]);
        assert_eq!(zigzag(i32::MAX as i64), 4_294_967_294);
        assert_eq!(zigzag(i64::MAX), u64::MAX - 1);
        assert_eq!(zigzag(i64::MIN), u64::MAX);
    }

    #[test]
    fn values_by_hand() {
        let v = |x: Value| {
            let mut b = Vec::new();
            put_value(&mut b, &x, None);
            b
        };
        assert_eq!(v(Value::Null), [0]);
        assert_eq!(v(Value::Bool(true)), [2]);
        assert_eq!(v(Value::Int(-3)), [3, 5]);
        // 2.5 is exactly a float32: tag 7 and 4 bytes (0x40200000 little-endian).
        assert_eq!(v(Value::Float(2.5)), [7, 0x00, 0x00, 0x20, 0x40]);
        // 0.1 isn't: tag 4 and the 8 bytes of the float64.
        assert_eq!(v(Value::Float(0.1)), [&[4u8][..], &0.1f64.to_le_bytes()].concat());
        assert_eq!(v(Value::Text("hi".into())), [6, 2, b'h', b'i']);
    }

    #[test]
    fn codes_by_hand() {
        // Session 0, seq 1: body 000000001, only the 9th character is non-zero: 9 * 1 = 9.
        assert_eq!(format_code(0, 1), "000000-0019");
        // Session 1, seq 1: 6 * 1 + 9 * 1 = 15, the 16th letter of the alphabet, F.
        assert_eq!(format_code(1, 1), "000001-001F");
        // Session 31 (Z), seq 32 (010): 6 * 31 + 8 * 1 = 194; 194 mod 31 = 8.
        assert_eq!(format_code(31, 32), "00000Z-0108");
        // A seq past 3 characters makes the code longer: 32,768 = 32^3 is 1000, and the
        // 1 is the 7th character: 7 * 1 = 7.
        assert_eq!(format_code(0, 32_768), "000000-10007");
        assert_eq!(parse_code("00000z 0108"), Some((31, 32)));
        assert_eq!(parse_code("OOOOOZ-O1O8"), Some((31, 32)));
        // One wrong character fails the check instead of pointing somewhere else.
        assert_eq!(parse_code("00000Z-0118"), None);
        for (s, q) in [(0u32, 0u64), (0x3FFF_FFFF, 1), (123_456, 98_765_432)] {
            assert_eq!(parse_code(&format_code(s, q)), Some((s, q)));
        }
    }

    #[test]
    fn fnv_by_hand() {
        assert_eq!(fnv64(b""), 0xcbf29ce484222325);
        assert_eq!(fnv64(b"a"), 0xaf63dc4c8601ec8c);
    }
}
