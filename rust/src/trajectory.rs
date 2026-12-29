//! Trajectory recording: the sequence of intermediate states, streamed to disk as they happen.
//!
//! This exists early because it is **nearly free to collect and impossible to backfill.** A run
//! that did not record its intermediates cannot be asked about them later; it has to be run
//! again, and if anything about the machine or the code has moved, the re-run is a different
//! run. So the cheap thing to do is record from the first training run onward.
//!
//! What it is *for* is measuring structure rather than reusing it: from one origin, where does
//! this input travel, where does that one, do they share territory before diverging. Those are
//! questions nobody can ask of a closed API, because the intermediate states never come out.
//! Here they are a file.
//!
//! # Streamable, not one giant blob
//!
//! Frames are **length-prefixed and appended**, so:
//!
//! - a reader *could* walk the file without loading it and skip frames it does not want — the
//!   layout permits that, though the only reader here is [`read`], which takes the whole slice,
//! - a writer never has to know how long the run will be or seek back to fix a header,
//! - a run killed halfway leaves a file whose complete frames are all still readable. The
//!   truncated last frame is detected and reported, not guessed at.
//!
//! That last one is the reason for per-frame digests rather than one digest over the file: a
//! whole-file digest means a crashed run loses everything, which for a recording that is meant
//! to be switched on and forgotten is the wrong trade.
//!
//! # The format
//!
//! ```text
//! magic     8 bytes   "BURSTTRJ"
//! version   u32       format version; 1 is the only one that exists
//! flags     u32       reserved, must be 0
//! meta      varint n, then n x (string key, string value)
//! then, repeated to the end of the file:
//!   varint  how many bytes the rest of this frame is (so a reader can skip it)
//!   varint  step
//!   string  name
//!   varint  rank, then rank x varint dimension
//!   f32s    the numbers, little-endian, row-major
//!   u64     FNV-1a over this frame's bytes, the length prefix included
//! ```
//!
//! # Cost
//!
//! Measured, not asserted: `examples/trajectory.rs` times a training run with recording off,
//! with it on to a file, and with it on to a sink that throws the bytes away, so the cost splits
//! into "what the tap and the copy cost" and "what the disk costs". The figures are in
//! `rust/README.md` beside the command.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::determinism::Digest;
use crate::tensor::Tensor;
use crate::trace::{fnv64, put_varint};

pub const MAGIC: &[u8; 8] = b"BURSTTRJ";
pub const VERSION: u32 = 1;

/// What can be wrong with a trajectory file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    NotATrajectory {
        found: Vec<u8>,
    },
    UnknownVersion {
        found: u32,
        understood: u32,
    },
    UnknownFlags {
        found: u32,
    },
    /// The file ends inside a frame. `complete_frames` were read before it; they are good.
    TruncatedTail {
        complete_frames: usize,
        bytes_left: usize,
    },
    /// A frame's digest does not match its bytes.
    BadFrame {
        frame: usize,
        stored: u64,
        computed: u64,
    },
    BadUtf8 {
        frame: usize,
    },
    /// A frame's body does not parse: its step, name or shape is missing or malformed. Its own
    /// variant rather than BadUtf8's, because "the name is not UTF-8" and "the shape ran off the
    /// end of the frame" are different failures and reporting one as the other sends you looking
    /// in the wrong place.
    BadFrameBody {
        frame: usize,
        what: &'static str,
    },
    Header {
        what: &'static str,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NotATrajectory { found } => {
                write!(
                    f,
                    "not a burst trajectory: expected the magic {MAGIC:?}, found {found:?}"
                )
            }
            Error::UnknownVersion { found, understood } => write!(
                f,
                "this trajectory is format version {found}; this build understands {understood}"
            ),
            Error::UnknownFlags { found } => {
                write!(
                    f,
                    "trajectory has flags {found:#x} set, which this build does not understand"
                )
            }
            Error::TruncatedTail {
                complete_frames,
                bytes_left,
            } => write!(
                f,
                "trajectory ends inside a frame, with {bytes_left} bytes left over. The \
                 {complete_frames} complete frames before it are intact and were returned — this \
                 is what a run that was killed while recording looks like, and is usually fine"
            ),
            Error::BadFrame {
                frame,
                stored,
                computed,
            } => write!(
                f,
                "frame {frame} is corrupt: it says {stored:016x}, its bytes say {computed:016x}"
            ),
            Error::BadUtf8 { frame } => write!(f, "frame {frame} has a name that is not UTF-8"),
            Error::BadFrameBody { frame, what } => {
                write!(f, "frame {frame} does not parse: {what}")
            }
            Error::Header { what } => write!(f, "trajectory header is malformed: {what}"),
        }
    }
}

impl std::error::Error for Error {}

/// One recorded state.
///
/// No `PartialEq`: `Tensor` deliberately has none, because "are these the same numbers" is a
/// question about bits and [`Frame::digest`] is the answer. Comparing frames with `==` would
/// invite the tolerance question this repo spends its time avoiding.
#[derive(Clone, Debug)]
pub struct Frame {
    /// Which step of the run this came from. Whatever the caller means by a step.
    pub step: u64,
    /// Which tap it came from.
    pub name: String,
    pub values: Tensor,
}

impl Frame {
    pub fn digest(&self) -> Digest {
        Digest::of_f32(&self.values.to_vec())
    }
}

/// Where a recording goes. A file normally; a counter when what you want to know is what the
/// recording costs without the disk in the way.
pub enum Sink {
    File(BufWriter<File>),
    /// Throws the bytes away and counts them. For measuring the tap and the copy on their own.
    Null {
        bytes: u64,
    },
    /// Keeps the bytes in memory, for tests.
    Memory(Vec<u8>),
}

impl Sink {
    fn write_all(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        match self {
            Sink::File(w) => w.write_all(bytes),
            Sink::Null { bytes: n } => {
                *n += bytes.len() as u64;
                Ok(())
            }
            Sink::Memory(v) => {
                v.extend_from_slice(bytes);
                Ok(())
            }
        }
    }
}

/// Writes frames as they arrive. Appends; never seeks back.
pub struct Recorder {
    sink: Sink,
    frames: u64,
    bytes: u64,
}

impl Recorder {
    fn start(mut sink: Sink, meta: &[(&str, &str)]) -> std::io::Result<Recorder> {
        let mut head = Vec::new();
        head.extend_from_slice(MAGIC);
        head.extend_from_slice(&VERSION.to_le_bytes());
        head.extend_from_slice(&0u32.to_le_bytes());
        put_varint(&mut head, meta.len() as u64);
        for (k, v) in meta {
            put_string(&mut head, k);
            put_string(&mut head, v);
        }
        sink.write_all(&head)?;
        let bytes = head.len() as u64;
        Ok(Recorder { sink, frames: 0, bytes })
    }

    /// Record to a file, **creating it or truncating an existing one**. The "appends" in this
    /// struct's description is about the byte stream — frames are only ever added to the end,
    /// never seeked back over — not about the file: pointing this at an existing recording
    /// replaces it. The parent directory must exist.
    pub fn to_file(path: impl AsRef<Path>, meta: &[(&str, &str)]) -> std::io::Result<Recorder> {
        Recorder::start(Sink::File(BufWriter::new(File::create(path)?)), meta)
    }

    /// Record nowhere, counting the bytes. For measuring what recording costs without the disk.
    pub fn to_null(meta: &[(&str, &str)]) -> Recorder {
        Recorder::start(Sink::Null { bytes: 0 }, meta).expect("a null sink cannot fail")
    }

    /// Record into memory, for tests.
    pub fn to_memory(meta: &[(&str, &str)]) -> Recorder {
        Recorder::start(Sink::Memory(Vec::new()), meta).expect("memory cannot fail")
    }

    /// Append one state.
    pub fn push(&mut self, step: u64, name: &str, values: &Tensor) -> std::io::Result<()> {
        let mut body = Vec::new();
        put_varint(&mut body, step);
        put_string(&mut body, name);
        let shape = values.shape();
        put_varint(&mut body, shape.len() as u64);
        for d in shape {
            put_varint(&mut body, *d as u64);
        }
        for x in values.to_vec() {
            body.extend_from_slice(&x.to_le_bytes());
        }

        let mut frame = Vec::with_capacity(body.len() + 16);
        put_varint(&mut frame, body.len() as u64);
        frame.extend_from_slice(&body);
        let digest = fnv64(&frame);
        frame.extend_from_slice(&digest.to_le_bytes());

        self.sink.write_all(&frame)?;
        self.frames += 1;
        self.bytes += frame.len() as u64;
        Ok(())
    }

    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// How many bytes have been handed to the sink, header included.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Flush. A `Recorder` dropped without this still flushes, but silently: call it when you
    /// want to know whether the write worked.
    pub fn finish(mut self) -> std::io::Result<u64> {
        if let Sink::File(w) = &mut self.sink {
            w.flush()?;
        }
        Ok(self.frames)
    }

    /// The bytes written so far, for a memory recorder.
    pub fn as_memory(&self) -> Option<&[u8]> {
        match &self.sink {
            Sink::Memory(v) => Some(v),
            _ => None,
        }
    }
}

/// A trajectory read back: its metadata, its complete frames, and whatever was wrong with it.
#[derive(Debug)]
pub struct Reading {
    pub meta: Vec<(String, String)>,
    pub frames: Vec<Frame>,
    /// `Some` when the file was not perfectly formed. The frames before the problem are still
    /// in `frames`: a killed run is the expected case, not an exceptional one.
    pub problem: Option<Error>,
}

impl Reading {
    pub fn meta_get(&self, key: &str) -> Option<&str> {
        self.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    /// Every frame from one tap, in order.
    pub fn from_tap<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Frame> + 'a {
        self.frames.iter().filter(move |f| f.name == name)
    }

    /// The tap names that appear, in the order they first appear.
    pub fn taps(&self) -> Vec<&str> {
        let mut seen: Vec<&str> = Vec::new();
        for f in &self.frames {
            if !seen.contains(&f.name.as_str()) {
                seen.push(&f.name);
            }
        }
        seen
    }
}

/// Read a whole trajectory. A malformed header is an error; a malformed *tail* is not, because
/// that is what a run killed mid-write looks like and its earlier frames are still good.
pub fn read(bytes: &[u8]) -> Result<Reading, Error> {
    if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
        return Err(Error::NotATrajectory {
            found: bytes[..bytes.len().min(MAGIC.len())].to_vec(),
        });
    }
    let mut at = MAGIC.len();
    let u32_at = |at: &mut usize| -> Result<u32, Error> {
        if bytes.len() < *at + 4 {
            return Err(Error::Header {
                what: "it ends before the version and flags",
            });
        }
        let v = u32::from_le_bytes(bytes[*at..*at + 4].try_into().expect("4 bytes"));
        *at += 4;
        Ok(v)
    };
    let version = u32_at(&mut at)?;
    if version != VERSION {
        return Err(Error::UnknownVersion {
            found: version,
            understood: VERSION,
        });
    }
    let flags = u32_at(&mut at)?;
    if flags != 0 {
        return Err(Error::UnknownFlags { found: flags });
    }

    let mut meta = Vec::new();
    let count = varint(bytes, &mut at).ok_or(Error::Header {
        what: "the metadata count is missing",
    })?;
    for _ in 0..count {
        let k = string(bytes, &mut at).ok_or(Error::Header {
            what: "a metadata key is truncated",
        })?;
        let v = string(bytes, &mut at).ok_or(Error::Header {
            what: "a metadata value is truncated",
        })?;
        meta.push((k, v));
    }

    let mut frames = Vec::new();
    loop {
        if at == bytes.len() {
            return Ok(Reading {
                meta,
                frames,
                problem: None,
            });
        }
        let frame_start = at;
        let Some(len) = varint(bytes, &mut at) else {
            return Ok(truncated(meta, frames, bytes.len() - frame_start));
        };
        let len = len as usize;
        // `len` is a varint straight out of the file, so it can be anything up to u64::MAX.
        // `at + len + 8` overflowed in debug and wrapped *past* this guard in release, where the
        // next line then indexed a slice at 18446744073709551612. So: subtract, never add.
        //
        // But `len > bytes.len().saturating_sub(at).saturating_sub(8)` was still wrong. With
        // fewer than 8 bytes left the two saturating subtractions collapse to 0, so the guard
        // became `len > 0` and a `len` of exactly **zero** went straight through — then
        // `bytes[body_end..body_end + 8]` read past the end and panicked, in debug and release
        // alike. Check the remainder against 8 first, so the subtraction cannot collapse.
        let remaining = bytes.len() - at;
        if remaining < 8 || len > remaining - 8 {
            return Ok(truncated(meta, frames, bytes.len() - frame_start));
        }
        let body_end = at + len;
        let stored = u64::from_le_bytes(bytes[body_end..body_end + 8].try_into().expect("8 bytes"));
        let computed = fnv64(&bytes[frame_start..body_end]);
        if stored != computed {
            let problem = Error::BadFrame {
                frame: frames.len(),
                stored,
                computed,
            };
            return Ok(Reading {
                meta,
                frames,
                problem: Some(problem),
            });
        }

        let mut p = at;
        let at_frame = frames.len();
        let bad = move |what: &'static str| Error::BadFrameBody { frame: at_frame, what };
        // Every number in the body is read from `bytes[..body_end]`, not from the whole file, so
        // a varint cannot run on into the frame's digest or into the next frame. Without this the
        // step, rank and dimensions could all read past the body.
        let body = &bytes[..body_end];
        let step = varint(body, &mut p).ok_or_else(|| bad("the step is missing"))?;
        // Tell the two failures apart properly. The previous version guarded on
        // `name_at < body_end`, which is true of every frame with a body, so the "runs past the
        // end" arm was dead and a truncated name always surfaced as BadUtf8 — exactly the
        // one-error-wearing-another's-code failure BadFrameBody exists to avoid.
        let mut probe = p;
        let declared = varint(body, &mut probe).ok_or_else(|| bad("the name length is missing"))?;
        if declared > (body_end - probe) as u64 {
            return Err(bad("the name runs past the end of the frame"));
        }
        let name = string_within(body, &mut p, body_end).ok_or(Error::BadUtf8 { frame: at_frame })?;
        let rank = varint(body, &mut p).ok_or_else(|| bad("the rank is missing"))? as usize;
        // The rank comes out of the file. Each dimension is at least one byte, so a rank larger
        // than the bytes left cannot be real — and handing it to Vec::with_capacity would abort
        // the process with "capacity overflow" instead of returning the error this function
        // promises. A 38-byte file with rank = u64::MAX used to do exactly that.
        if rank > body_end - p {
            return Err(bad("the rank is larger than the bytes left in the frame"));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(varint(body, &mut p).ok_or_else(|| bad("a dimension is missing"))? as usize);
        }
        // Same for the element count: checked, and required to match the bytes actually left,
        // which also covers trailing rubbish inside a body that the writer could not produce.
        let n = shape
            .iter()
            .try_fold(1usize, |acc, d| acc.checked_mul(*d))
            .ok_or_else(|| bad("the dimensions multiply to more than can exist"))?;
        // A zero dimension used to walk straight through this: any dim of 0 makes n == 0, and
        // n * 4 == 0 matched a body with no values left, so a forged frame declaring [0, 5] was
        // accepted as valid with a nonsense shape. A recorded tensor always has numbers in it.
        if shape.contains(&0) {
            return Err(bad("a dimension is zero, so the frame holds no numbers"));
        }
        if n.checked_mul(4) != Some(body_end - p) {
            return Err(bad("the shape does not account for exactly the bytes in the frame"));
        }
        let mut values = Vec::with_capacity(n);
        for _ in 0..n {
            values.push(f32::from_le_bytes(bytes[p..p + 4].try_into().expect("4 bytes")));
            p += 4;
        }
        // Guaranteed by the check above, now that nothing can read past body_end.
        debug_assert_eq!(p, body_end);
        frames.push(Frame {
            step,
            name,
            values: Tensor::from_vec(values, &shape),
        });
        at = body_end + 8;
    }
}

fn truncated(meta: Vec<(String, String)>, frames: Vec<Frame>, bytes_left: usize) -> Reading {
    let problem = Error::TruncatedTail {
        complete_frames: frames.len(),
        bytes_left,
    };
    Reading {
        meta,
        frames,
        problem: Some(problem),
    }
}

pub fn read_file(path: impl AsRef<Path>) -> std::io::Result<Result<Reading, Error>> {
    Ok(read(&std::fs::read(path)?))
}

// ---------- small readers ----------

fn put_string(out: &mut Vec<u8>, s: &str) {
    put_varint(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

fn varint(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let b = *bytes.get(*at)?;
        *at += 1;
        v |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Some(v);
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
}

/// A length-prefixed string, refusing a length that runs past `limit`.
///
/// `limit` is the end of the structure the string belongs to — the end of a frame, not the end of
/// the file — so a name cannot be decoded out of the bytes of a following frame. And the check
/// subtracts rather than adding: `*at + n` overflowed in debug and wrapped past the guard in
/// release, where the slice index then panicked.
fn string_within(bytes: &[u8], at: &mut usize, limit: usize) -> Option<String> {
    let n = varint(bytes, at)? as usize;
    if n > limit.min(bytes.len()).saturating_sub(*at) {
        return None;
    }
    let s = String::from_utf8(bytes[*at..*at + n].to_vec()).ok()?;
    *at += n;
    Some(s)
}

fn string(bytes: &[u8], at: &mut usize) -> Option<String> {
    string_within(bytes, at, bytes.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(xs: &[f32]) -> Tensor {
        Tensor::from_vec(xs.to_vec(), &[xs.len()])
    }

    fn sample() -> Vec<u8> {
        let mut r = Recorder::to_memory(&[("what", "a test"), ("model", "none")]);
        r.push(0, "block.0.resid", &t(&[1.0, 2.0])).expect("memory");
        r.push(0, "block.1.resid", &t(&[3.0, 4.0])).expect("memory");
        r.push(1, "block.0.resid", &t(&[5.0, 6.0])).expect("memory");
        r.as_memory().expect("memory sink").to_vec()
    }

    #[test]
    fn frames_round_trip_in_order() {
        let got = read(&sample()).expect("reads");
        assert!(got.problem.is_none());
        assert_eq!(got.frames.len(), 3);
        assert_eq!(got.frames[0].name, "block.0.resid");
        assert_eq!(got.frames[0].step, 0);
        assert_eq!(got.frames[2].step, 1);
        assert_eq!(got.frames[2].values.to_vec(), vec![5.0, 6.0]);
        assert_eq!(got.meta_get("what"), Some("a test"));
    }

    #[test]
    fn frames_can_be_read_per_tap() {
        let got = read(&sample()).expect("reads");
        let one: Vec<u64> = got.from_tap("block.0.resid").map(|f| f.step).collect();
        assert_eq!(one, vec![0, 1]);
        assert_eq!(got.taps(), vec!["block.0.resid", "block.1.resid"]);
    }

    #[test]
    fn a_run_killed_mid_write_keeps_the_frames_it_finished() {
        // The case this format exists to handle: recording is meant to be switched on and
        // forgotten, so a crash must not cost the whole file.
        let full = sample();
        for cut in [full.len() - 1, full.len() - 9, full.len() - 20] {
            let got = read(&full[..cut]).expect("the header is still fine");
            assert!(
                matches!(got.problem, Some(Error::TruncatedTail { .. })),
                "cut at {cut}: {:?}",
                got.problem
            );
            assert!(!got.frames.is_empty(), "cut at {cut} lost every frame");
            // Whatever survived is correct, not merely present.
            assert_eq!(got.frames[0].values.to_vec(), vec![1.0, 2.0]);
        }
    }

    #[test]
    fn the_truncation_message_says_the_earlier_frames_are_fine() {
        let full = sample();
        let got = read(&full[..full.len() - 5]).expect("header fine");
        let msg = got.problem.expect("a problem").to_string();
        assert!(msg.contains("are intact"), "{msg}");
    }

    #[test]
    fn a_corrupt_frame_is_caught_and_the_ones_before_it_are_kept() {
        // Corrupt the LAST frame specifically, so the assertion about which frame is reported is
        // exact. (An earlier version flipped a byte at len/2 and assumed that landed in frame 1;
        // it landed in frame 0, and the test failed for the right reason.)
        let mut bytes = sample();
        let at = bytes.len() - 10; // inside the third frame's body, before its 8-byte digest
        bytes[at] ^= 1;
        let got = read(&bytes).expect("the header is fine");
        match got.problem {
            Some(Error::BadFrame { frame, .. }) => assert_eq!(frame, 2, "the third frame is the corrupt one"),
            other => panic!("expected BadFrame, got {other:?}"),
        }
        // The two good frames before it are returned, and are right.
        assert_eq!(got.frames.len(), 2);
        assert_eq!(got.frames[0].values.to_vec(), vec![1.0, 2.0]);
        assert_eq!(got.frames[1].values.to_vec(), vec![3.0, 4.0]);
    }

    #[test]
    fn corrupting_a_middle_frame_keeps_the_ones_before_it() {
        // A frame's digest covers that frame alone, so damage in the middle of the file does not
        // make the earlier frames unreadable — the read stops at the damage, which is the most a
        // one-pass format can do without an index. (This test was named "the first frame" and
        // asserted only that *some* frame was bad, so it passed whichever one the byte hit — the
        // same assumption the test above it exists to correct.)
        let mut bytes = sample();
        // The header is magic(8) + version(4) + flags(4) + meta; the first frame starts after it.
        // Flipping a byte in the first frame's numbers is enough.
        let at = bytes.len() - 60;
        bytes[at] ^= 1;
        let got = read(&bytes).expect("the header is fine");
        // Assert WHICH frame, not just that some frame was bad. The test above this one exists
        // because an earlier version assumed where a byte landed; this one was making the same
        // assumption one line later.
        match got.problem {
            Some(Error::BadFrame { frame, .. }) => {
                assert_eq!(frame, got.frames.len(), "the reported frame is the first bad one");
                assert_eq!(frame, 1, "byte len-60 lands in the second frame of this sample");
            }
            other => panic!("expected BadFrame, got {other:?}"),
        }
    }

    #[test]
    fn something_else_is_not_a_trajectory() {
        let e = read(b"this is not a trajectory at all").unwrap_err();
        assert!(matches!(e, Error::NotATrajectory { .. }), "{e}");
    }

    #[test]
    fn a_future_version_is_refused() {
        let mut bytes = sample();
        bytes[8..12].copy_from_slice(&7u32.to_le_bytes());
        assert_eq!(
            read(&bytes).unwrap_err(),
            Error::UnknownVersion {
                found: 7,
                understood: 1
            }
        );
    }

    #[test]
    fn an_empty_recording_is_valid() {
        let r = Recorder::to_memory(&[]);
        let got = read(r.as_memory().expect("memory")).expect("reads");
        assert!(got.frames.is_empty() && got.problem.is_none());
    }

    #[test]
    fn shapes_and_odd_floats_survive() {
        let mut r = Recorder::to_memory(&[]);
        let odd = Tensor::from_vec(vec![f32::NAN, -0.0, 0.0, f32::INFINITY], &[2, 2]);
        r.push(3, "odd", &odd).expect("memory");
        let got = read(r.as_memory().expect("memory")).expect("reads");
        let v = got.frames[0].values.to_vec();
        assert_eq!(got.frames[0].values.shape(), &[2, 2]);
        assert!(v[0].is_nan());
        assert_eq!(v[1].to_bits(), (-0.0f32).to_bits(), "-0.0 must not come back as 0.0");
        assert_eq!(v[3], f32::INFINITY);
    }

    /// Build a frame by hand with a chosen rank, so a crafted file can be tested without a
    /// writer that is able to produce one.
    fn forged_frame(rank_bytes: &[u8]) -> Vec<u8> {
        let mut head = Vec::new();
        head.extend_from_slice(MAGIC);
        head.extend_from_slice(&VERSION.to_le_bytes());
        head.extend_from_slice(&0u32.to_le_bytes());
        put_varint(&mut head, 0); // no metadata

        let mut body = Vec::new();
        put_varint(&mut body, 0); // step
        put_string(&mut body, "t"); // name
        body.extend_from_slice(rank_bytes); // the rank, as given

        let mut frame = Vec::new();
        put_varint(&mut frame, body.len() as u64);
        frame.extend_from_slice(&body);
        let digest = fnv64(&frame);
        frame.extend_from_slice(&digest.to_le_bytes());

        head.extend_from_slice(&frame);
        head
    }

    #[test]
    fn a_crafted_rank_is_an_error_and_not_a_capacity_overflow() {
        // The frame digest is unkeyed, so anyone writing a file can match it — which means `rank`
        // and the element count reach the reader as hostile input. Handing them to
        // `Vec::with_capacity` aborted the process with "capacity overflow": a 38-byte file with
        // rank = u64::MAX was enough. That contradicts this module's whole contract, which is
        // that a damaged file is *reported* rather than fatal.
        let mut max = Vec::new();
        put_varint(&mut max, u64::MAX);
        match read(&forged_frame(&max)) {
            Err(Error::BadFrameBody { .. }) => {}
            other => panic!("a rank of u64::MAX gave {other:?}"),
        }

        // And a large-but-finite rank, which would have OOMed rather than overflowed.
        let mut big = Vec::new();
        put_varint(&mut big, 1 << 40);
        assert!(matches!(read(&forged_frame(&big)), Err(Error::BadFrameBody { .. })));
    }

    fn bare_header() -> Vec<u8> {
        let mut h = Vec::new();
        h.extend_from_slice(MAGIC);
        h.extend_from_slice(&VERSION.to_le_bytes());
        h.extend_from_slice(&0u32.to_le_bytes());
        put_varint(&mut h, 0); // no metadata
        h
    }

    #[test]
    fn a_crafted_frame_length_is_reported_not_a_panic() {
        // The frame length prefix is read BEFORE its frame's digest can be checked, so a single
        // flipped bit in a real recording reaches this — it is ordinary bit-rot, not only a
        // crafted file. `at + len + 8` overflowed in debug and wrapped past the guard in release,
        // where the next line indexed a slice at 18446744073709551612.
        let mut b = bare_header();
        put_varint(&mut b, u64::MAX);
        b.extend_from_slice(&[0u8; 8]);
        let got = read(&b).expect("the header is fine");
        assert!(
            matches!(got.problem, Some(Error::TruncatedTail { .. })),
            "{:?}",
            got.problem
        );

        // And a large-but-finite length, which wrapped differently.
        let mut b = bare_header();
        put_varint(&mut b, 1 << 60);
        b.extend_from_slice(&[0u8; 8]);
        assert!(read(&b).expect("header fine").problem.is_some());

        // And ZERO, which the first fix missed. With fewer than 8 bytes left the two saturating
        // subtractions in the old guard collapsed to 0, so the test became `len > 0` and a length
        // of exactly zero went through — then the digest read past the end and panicked, in debug
        // and release alike. Both of the tests above used huge lengths; neither used zero.
        for tail in 0..8usize {
            let mut b = bare_header();
            put_varint(&mut b, 0);
            b.extend_from_slice(&vec![0u8; tail]);
            let got = read(&b).expect("the header is fine");
            assert!(
                matches!(got.problem, Some(Error::TruncatedTail { .. })),
                "a zero length with a {tail}-byte tail gave {:?}",
                got.problem
            );
        }
    }

    #[test]
    fn no_frame_length_at_all_can_make_the_reader_panic() {
        // Two fixes in a row missed a case the one before had not thought of (first the overflow,
        // then zero). So: sweep every length the prefix can encode in one byte against every tail
        // length that fits, and require an answer rather than a crash. A brute force is the only
        // honest way to stop claiming "all of them" a third time.
        for len in 0u64..=130 {
            for tail in 0..20usize {
                let mut b = bare_header();
                put_varint(&mut b, len);
                b.extend_from_slice(&vec![0xABu8; tail]);
                // The only requirement is that it answers. Which answer depends on the bytes.
                let _ = read(&b);
            }
        }
    }

    #[test]
    fn a_zero_dimension_is_refused() {
        // Any dim of 0 makes the element count 0, and 0 * 4 == 0 matched a body with no values
        // left — so a forged frame declaring [0, 5] was accepted as valid, carrying a nonsense
        // shape. The "exactly the bytes" check was not as exhaustive as it read.
        let mut body = Vec::new();
        put_varint(&mut body, 0);
        put_string(&mut body, "t");
        put_varint(&mut body, 2);
        put_varint(&mut body, 0);
        put_varint(&mut body, 5);
        let mut frame = Vec::new();
        put_varint(&mut frame, body.len() as u64);
        frame.extend_from_slice(&body);
        frame.extend_from_slice(&fnv64(&frame).to_le_bytes());
        let mut b = bare_header();
        b.extend_from_slice(&frame);
        match read(&b) {
            Err(Error::BadFrameBody { what, .. }) => assert!(what.contains("zero"), "{what}"),
            other => panic!("a shape of [0, 5] gave {other:?}"),
        }
    }

    #[test]
    fn a_crafted_name_length_is_reported_not_a_panic() {
        // Same shape of bug one level down, in `string`.
        let mut body = Vec::new();
        put_varint(&mut body, 0); // step
        put_varint(&mut body, u64::MAX); // the name length
        let mut frame = Vec::new();
        put_varint(&mut frame, body.len() as u64);
        frame.extend_from_slice(&body);
        let d = fnv64(&frame);
        frame.extend_from_slice(&d.to_le_bytes());
        let mut b = bare_header();
        b.extend_from_slice(&frame);
        match read(&b) {
            Err(Error::BadFrameBody { what, .. }) => assert!(what.contains("name"), "{what}"),
            other => panic!("expected BadFrameBody about the name, got {other:?}"),
        }
    }

    #[test]
    fn a_truncated_name_is_not_reported_as_bad_utf8() {
        // The arm that distinguishes these used to be dead, so every truncated name came back as
        // BadUtf8 — one error wearing another's code, which is what BadFrameBody exists to avoid.
        let mut body = Vec::new();
        put_varint(&mut body, 0); // step
        put_varint(&mut body, 50); // a name longer than the frame
        body.extend_from_slice(b"short");
        let mut frame = Vec::new();
        put_varint(&mut frame, body.len() as u64);
        frame.extend_from_slice(&body);
        let d = fnv64(&frame);
        frame.extend_from_slice(&d.to_le_bytes());
        let mut b = bare_header();
        b.extend_from_slice(&frame);
        match read(&b) {
            Err(Error::BadFrameBody { what, .. }) => {
                assert!(what.contains("runs past the end"), "{what}")
            }
            other => panic!("a truncated name gave {other:?}, not BadFrameBody"),
        }
    }

    #[test]
    fn a_name_cannot_be_read_out_of_the_following_frames_bytes() {
        // The length used to be bounded against the whole file rather than the frame, so a name
        // could be decoded from bytes belonging to the next frame.
        let mut body = Vec::new();
        put_varint(&mut body, 0);
        put_varint(&mut body, 20); // longer than this frame, shorter than the file
        body.extend_from_slice(b"ab");
        let mut frame = Vec::new();
        put_varint(&mut frame, body.len() as u64);
        frame.extend_from_slice(&body);
        frame.extend_from_slice(&fnv64(&frame).to_le_bytes());
        let mut b = bare_header();
        b.extend_from_slice(&frame);
        b.extend_from_slice(&[b'x'; 64]); // plenty of bytes after it
        assert!(matches!(read(&b), Err(Error::BadFrameBody { .. })));
    }

    #[test]
    fn a_shape_that_does_not_account_for_the_frames_bytes_is_refused() {
        // Claim a 2 x 2 shape in a frame that carries no numbers. Nothing the writer can produce,
        // and it used to be read as a tensor of whatever happened to follow.
        let mut rank2 = Vec::new();
        put_varint(&mut rank2, 2);
        put_varint(&mut rank2, 2);
        put_varint(&mut rank2, 2);
        match read(&forged_frame(&rank2)) {
            Err(Error::BadFrameBody { what, .. }) => {
                assert!(what.contains("exactly the bytes"), "{what}")
            }
            other => panic!("expected BadFrameBody, got {other:?}"),
        }
    }

    #[test]
    fn a_null_sink_counts_what_a_file_would_have_held() {
        let meta = [("a", "b")];
        let mut null = Recorder::to_null(&meta);
        let mut mem = Recorder::to_memory(&meta);
        for step in 0..5 {
            null.push(step, "t", &t(&[1.0, 2.0, 3.0])).expect("null");
            mem.push(step, "t", &t(&[1.0, 2.0, 3.0])).expect("memory");
        }
        assert_eq!(null.bytes() as usize, mem.as_memory().expect("memory").len());
    }
}
