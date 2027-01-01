//! Snapshot, restore and branch: a model's whole runtime state as bytes you can put back.
//!
//! [`crate::regularise::Checkpoint`] copies the parameters, which is what early stopping needs
//! and **not** enough to carry a run on from. Restore parameters alone and the next step is
//! different, because three other things moved:
//!
//! - the **optimizer's** state (AdamW's `m`, `v` and step count `t` — restore weights without
//!   them and the first step after is a bias-corrected step 1 again),
//! - the **dropout stream** (how many numbers it has drawn depends on the shapes it was applied
//!   to, so it cannot be worked out from a step count),
//! - the **data order** — whichever [`Rng`](crate::rng::Rng) is choosing batches, which is
//!   [`Snapshotable`] too.
//!
//! A snapshot here is all of it, so "put it back and carry on" means carry on *identically*.
//!
//! # The three things it is for
//!
//! 1. **Save and restore.** Stop a run, start it again later, get the same bits you would have
//!    got without stopping. Tested, not hoped: `tests/snapshot.rs` runs 20 steps, snapshots at
//!    10, wanders on, comes back, and checks the result digests the same as 20 straight through.
//! 2. **Branch.** Restore the *same* origin N times and run N different continuations from it.
//!    This is the instrument a dial experiment needs: one fixed origin, one variable changed,
//!    everything else identical by construction rather than by care. [`Snapshot::branches`]
//!    does the restoring so it cannot be forgotten.
//! 3. **Read it later, or fail loudly.** The format is versioned and self-describing: the
//!    reader can list what is in a file without knowing what wrote it ([`Snapshot::describe`]),
//!    and every way of being wrong is an error that names the problem rather than a wrong
//!    answer. See "Failing loudly" below.
//!
//! # The format
//!
//! Little-endian throughout. Varints are the same 7-bits-a-byte encoding as [`crate::trace`],
//! reused rather than reinvented, as is its FNV hash.
//!
//! ```text
//! magic     8 bytes   "BURSTSNP"
//! version   u32       format version; 1 is the only one that exists
//! flags     u32       reserved, must be 0
//! meta      varint n, then n x (string key, string value)
//! entries   varint n, then n x:
//!             string  name
//!             u8      kind: 0 f32 tensor, 1 u64, 2 i64, 3 f32, 4 raw bytes
//!             varint  rank, then rank x varint dimension   (tensors only)
//!             payload the numbers, little-endian, row-major
//! digest    u64       FNV-1a over every byte above
//! ```
//!
//! A string is a varint length then that many UTF-8 bytes.
//!
//! **Self-describing** means the entry names, kinds and shapes are in the file. A snapshot taken
//! today can be opened in a year by code that has never heard of the model that wrote it, and it
//! can say what is inside. `meta` is where anything else goes — what wrote it, the git commit,
//! the step number — as plain strings, because a string stays readable.
//!
//! **Not compressed, and not interned.** Parameters are nearly all of the bytes and they do not
//! compress usefully, so a compressor would be complexity and a dependency for nothing. One pass
//! to write and one to read, with no index: this is for state, not for a database.
//!
//! **Three copies of every number, not four.** The parameters once, plus AdamW's `m` and `v`.
//! The optimizer does *not* store the parameters again; it stores a [`digest_of`] them and
//! checks it on the way back in. That saves a quarter of the file and removes a question nobody
//! wants to answer — when the model and the optimizer each hold a copy of the same weights,
//! which one wins on restore?
//!
//! # Failing loudly
//!
//! The requirement is that a snapshot read later either gives the right answer or says it
//! cannot. Every one of these is an [`Error`] that names the problem:
//!
//! | Wrong | What you get |
//! |---|---|
//! | Not a snapshot | `NotASnapshot`, with the first bytes it found |
//! | A version this code does not know | `UnknownVersion`, with both versions |
//! | Truncated or corrupt | `Truncated`, or `BadDigest` with both digests |
//! | A missing or duplicated entry | `MissingEntry` / `DuplicateEntry`, with the name |
//! | An entry of the wrong shape or kind | `WrongShape` / `WrongKind`, with both |
//! | A model of a different size | `WrongCount`, naming the thing that differs |
//! | An optimizer put onto the wrong weights | `ParamsMoved`, with both digests |
//!
//! The digest covers the whole file and is checked **before** any length prefix inside it is
//! believed, so an *accidentally* corrupt file cannot send the reader somewhere strange on the
//! way to finding out it is corrupt. It is a checksum and not a signature: FNV-1a is trivial to
//! forge, so a deliberately crafted file can carry a correct digest. The reader therefore does
//! not treat the digest as permission to trust the contents — dimensions are multiplied with
//! `checked_mul`, counts are not pre-allocated for, and a shape that cannot exist is an error
//! rather than an overflow.
//!
//! **A failed restore leaves the subject untouched — per [`Snapshotable`], not per composite.**
//! Each impl here reads and checks everything before writing anything, because a model
//! half-restored is worse than one not restored: it still runs. A *composite* subject — one whose
//! `restore_from` calls two others in turn, as the examples and tests do — does **not** inherit
//! that: a snapshot with good `model.*` entries and a bad `opt.*` one restores the weights and
//! then fails. If you need the stronger property across a composite, snapshot the subject before
//! restoring into it and put that back on error. (The qualification used to sit ten lines above
//! the sentence it qualified, so a reader arriving at the claim still met it unqualified. In a
//! module whose own history is claims outrunning the code, that ordering was the bug.)

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use crate::autograd::Var;
use crate::determinism::Digest;
use crate::tensor::Tensor;
use crate::trace::{fnv64, put_varint};

/// The magic at the start of every snapshot.
pub const MAGIC: &[u8; 8] = b"BURSTSNP";

/// The only format version that exists. Bump it when the layout changes in a way old readers
/// cannot handle; they will then refuse the file by name instead of misreading it.
pub const VERSION: u32 = 1;

/// Everything that can be wrong with a snapshot, each naming what was wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    NotASnapshot {
        found: Vec<u8>,
    },
    UnknownVersion {
        found: u32,
        understood: u32,
    },
    UnknownFlags {
        found: u32,
    },
    Truncated {
        wanted: usize,
        left: usize,
    },
    BadDigest {
        stored: u64,
        computed: u64,
    },
    BadUtf8 {
        at: usize,
    },
    UnknownKind {
        kind: u8,
        name: String,
    },
    MissingEntry {
        name: String,
    },
    DuplicateEntry {
        name: String,
    },
    WrongShape {
        name: String,
        wanted: Vec<usize>,
        found: Vec<usize>,
    },
    WrongKind {
        name: String,
        wanted: &'static str,
        found: &'static str,
    },
    /// The subject has a different number of parts than the snapshot does.
    WrongCount {
        what: &'static str,
        wanted: usize,
        found: usize,
    },
    /// An optimizer is being restored onto weights that are not the ones it was saved beside.
    ParamsMoved {
        stored: u64,
        found: u64,
    },
    /// A shape whose dimensions multiply to more than can exist.
    ImpossibleShape {
        name: String,
        shape: Vec<usize>,
    },
    /// An optimizer step count that is negative, or too large to be one.
    ImpossibleStepCount {
        found: i64,
    },
    /// A dropout rate that is not a probability. The raw bits, not an `f32`, so that `Error` can
    /// stay `Eq` and so that which NaN it was survives the report.
    ImpossibleDropoutRate {
        found_bits: u32,
    },
    /// An optimizer setting that cannot be one. The raw bits, not an `f32`, for the same two
    /// reasons as [`Error::ImpossibleDropoutRate`]: `Error` stays `Eq`, and which NaN it was
    /// survives the report. `must` says what the setting had to satisfy, because "lr is NaN" and
    /// "beta2 is 1.0" are refused for different arithmetic reasons.
    ImpossibleSetting {
        name: &'static str,
        found_bits: u32,
        must: &'static str,
    },
    /// A varint with more continuation bytes than a u64 can hold. Its own variant rather than
    /// `Truncated`: a number that does not fit and a file that ends early are different failures,
    /// and reporting one as the other with invented byte counts helps nobody.
    BadVarint {
        at: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotASnapshot { found } => {
                write!(f, "not a burst snapshot: expected the magic {MAGIC:?}, found {found:?}")
            }
            Error::UnknownVersion { found, understood } => write!(
                f,
                "this snapshot is format version {found}; this build of burst understands \
                 {understood}. Refusing to guess at the difference"
            ),
            Error::UnknownFlags { found } => {
                write!(
                    f,
                    "snapshot has flags {found:#x} set, which this build does not understand"
                )
            }
            Error::Truncated { wanted, left } => {
                write!(f, "snapshot ends early: wanted {wanted} more bytes, {left} left")
            }
            Error::BadDigest { stored, computed } => write!(
                f,
                "snapshot is corrupt: it says its digest is {stored:016x}, the bytes digest to \
                 {computed:016x}. Something changed between writing and reading"
            ),
            Error::BadUtf8 { at } => write!(f, "snapshot has a string at byte {at} that is not UTF-8"),
            Error::UnknownKind { kind, name } => {
                write!(
                    f,
                    "snapshot entry {name:?} has kind {kind}, which this build does not understand"
                )
            }
            Error::MissingEntry { name } => write!(f, "snapshot has no entry called {name:?}"),
            Error::DuplicateEntry { name } => write!(f, "snapshot has two entries called {name:?}"),
            Error::WrongShape { name, wanted, found } => write!(
                f,
                "snapshot entry {name:?} is {found:?}, but it is being restored into something of \
                 shape {wanted:?}. This is a snapshot of a different model"
            ),
            Error::WrongKind { name, wanted, found } => {
                write!(f, "snapshot entry {name:?} is {found}, not {wanted}")
            }
            Error::WrongCount { what, wanted, found } => write!(
                f,
                "snapshot has {found} {what}, the thing being restored has {wanted}. \
                 This is a snapshot of a different model"
            ),
            Error::ImpossibleStepCount { found } => write!(
                f,
                "snapshot says this optimizer has taken {found} steps, which is not a number of \
                 steps anything has taken. A negative count would make AdamW's bias correction \
                 negative and flip the sign of every step"
            ),
            Error::ImpossibleDropoutRate { found_bits } => write!(
                f,
                "snapshot says this model's dropout rate is {}, which is not a probability. \
                 Dropout::new refuses anything outside 0..=1 for a reason: above 1 the 1/(1 - p) \
                 scale goes negative, and NaN makes the p == 0.0 fast path false so every mask \
                 scales to NaN — in both cases the model trains, wrongly and quietly",
                f32::from_bits(*found_bits)
            ),
            Error::ImpossibleSetting { name, found_bits, must } => write!(
                f,
                "snapshot says this optimizer's {name} is {}, but it must be {must}. Restoring it \
                 would not fail: training would carry on and quietly produce nothing usable",
                f32::from_bits(*found_bits)
            ),
            Error::BadVarint { at } => write!(
                f,
                "snapshot has a number at byte {at} with more continuation bytes than a u64 can \
                 hold. The file is corrupt or was not written by burst"
            ),
            Error::ImpossibleShape { name, shape } => write!(
                f,
                "snapshot entry {name:?} claims shape {shape:?}, whose dimensions multiply to more \
                 than a usize can hold. The file is corrupt or was not written by burst"
            ),
            Error::ParamsMoved { stored, found } => write!(
                f,
                "this optimizer state was saved beside parameters digesting to {stored:016x}, and \
                 is being restored onto parameters digesting to {found:016x}. Restore the model \
                 first, or these are an optimizer and a model from different runs — in which case \
                 m and v are averages of someone else's gradients and training would carry on \
                 looking fine"
            ),
        }
    }
}

impl std::error::Error for Error {}

/// What one entry holds. Kept small on purpose: a snapshot is numbers and the few scalars that
/// say where a run is, not a general object graph.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Numbers plus a shape, row-major.
    Tensor(Vec<f32>, Vec<usize>),
    U64(u64),
    I64(i64),
    F32(f32),
    Bytes(Vec<u8>),
}

impl Value {
    fn kind_byte(&self) -> u8 {
        match self {
            Value::Tensor(..) => 0,
            Value::U64(_) => 1,
            Value::I64(_) => 2,
            Value::F32(_) => 3,
            Value::Bytes(_) => 4,
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Value::Tensor(..) => "a tensor",
            Value::U64(_) => "a u64",
            Value::I64(_) => "an i64",
            Value::F32(_) => "an f32",
            Value::Bytes(_) => "raw bytes",
        }
    }
}

/// A model's state as data: named entries plus free-form metadata.
///
/// Cheap to clone, which is what makes branching cheap: an origin is cloned, not re-read.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    /// The version this one was read from, or [`VERSION`] for one built in memory. `describe`
    /// reports this rather than the build's constant: in a self-describing format, every line of
    /// the description should come from the thing being described.
    version: u32,
    meta: BTreeMap<String, String>,
    /// In insertion order, because the order parameters were written in is the order they are
    /// restored in, and a stable order is what makes the digest stable.
    entries: Vec<(String, Value)>,
}

impl Default for Snapshot {
    fn default() -> Snapshot {
        Snapshot {
            version: VERSION,
            meta: BTreeMap::new(),
            entries: Vec::new(),
        }
    }
}

impl Snapshot {
    pub fn new() -> Snapshot {
        Snapshot::default()
    }

    /// The format version this snapshot was read from.
    pub fn version(&self) -> u32 {
        self.version
    }

    // ---------- putting things in ----------

    /// Add an entry. Panics on a duplicate name, because a duplicate is a bug in the writer and
    /// finding out at read time would be far too late.
    pub fn put(&mut self, name: impl Into<String>, value: Value) -> &mut Snapshot {
        let name = name.into();
        assert!(
            !self.entries.iter().any(|(n, _)| *n == name),
            "snapshot already has an entry called {name:?}"
        );
        self.entries.push((name, value));
        self
    }

    pub fn put_tensor(&mut self, name: impl Into<String>, t: &Tensor) -> &mut Snapshot {
        self.put(name, Value::Tensor(t.to_vec(), t.shape().to_vec()))
    }

    pub fn put_u64(&mut self, name: impl Into<String>, v: u64) -> &mut Snapshot {
        self.put(name, Value::U64(v))
    }

    pub fn put_i64(&mut self, name: impl Into<String>, v: i64) -> &mut Snapshot {
        self.put(name, Value::I64(v))
    }

    pub fn put_f32(&mut self, name: impl Into<String>, v: f32) -> &mut Snapshot {
        self.put(name, Value::F32(v))
    }

    /// Metadata: anything worth knowing about this snapshot, as a string. Overwrites.
    pub fn meta(&mut self, key: impl Into<String>, value: impl Into<String>) -> &mut Snapshot {
        self.meta.insert(key.into(), value.into());
        self
    }

    // ---------- getting things out ----------

    pub fn get(&self, name: &str) -> Result<&Value, Error> {
        self.entries
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v)
            .ok_or_else(|| Error::MissingEntry { name: name.into() })
    }

    /// A tensor, checked against the shape you expect.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor, Error> {
        match self.get(name)? {
            Value::Tensor(data, s) if s == shape => Ok(Tensor::from_vec(data.clone(), s)),
            Value::Tensor(_, s) => Err(Error::WrongShape {
                name: name.into(),
                wanted: shape.to_vec(),
                found: s.clone(),
            }),
            other => Err(Error::WrongKind {
                name: name.into(),
                wanted: "a tensor",
                found: other.kind_name(),
            }),
        }
    }

    pub fn u64(&self, name: &str) -> Result<u64, Error> {
        match self.get(name)? {
            Value::U64(v) => Ok(*v),
            other => Err(Error::WrongKind {
                name: name.into(),
                wanted: "a u64",
                found: other.kind_name(),
            }),
        }
    }

    pub fn i64(&self, name: &str) -> Result<i64, Error> {
        match self.get(name)? {
            Value::I64(v) => Ok(*v),
            other => Err(Error::WrongKind {
                name: name.into(),
                wanted: "an i64",
                found: other.kind_name(),
            }),
        }
    }

    pub fn f32(&self, name: &str) -> Result<f32, Error> {
        match self.get(name)? {
            Value::F32(v) => Ok(*v),
            other => Err(Error::WrongKind {
                name: name.into(),
                wanted: "an f32",
                found: other.kind_name(),
            }),
        }
    }

    pub fn meta_get(&self, key: &str) -> Option<&str> {
        self.meta.get(key).map(String::as_str)
    }

    pub fn meta_all(&self) -> &BTreeMap<String, String> {
        &self.meta
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(n, _)| n.as_str())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// How many f32s are in here, over every tensor entry.
    pub fn numbers(&self) -> usize {
        self.entries
            .iter()
            .map(|(_, v)| match v {
                Value::Tensor(d, _) => d.len(),
                _ => 0,
            })
            .sum()
    }

    /// What is in this snapshot, without knowing what wrote it. The self-describing part, as
    /// text a person can read.
    pub fn describe(&self) -> String {
        let mut s = format!(
            "burst snapshot, format version {}: {} entries, {} numbers, {} bytes\n",
            self.version,
            self.entries.len(),
            self.numbers(),
            self.to_bytes().len()
        );
        if !self.meta.is_empty() {
            s.push_str("metadata:\n");
            for (k, v) in &self.meta {
                s.push_str(&format!("  {k} = {v}\n"));
            }
        }
        s.push_str("entries:\n");
        for (name, v) in &self.entries {
            match v {
                Value::Tensor(d, shape) => s.push_str(&format!("  {name}: tensor {shape:?}, {} numbers\n", d.len())),
                Value::U64(x) => s.push_str(&format!("  {name}: u64 {x}\n")),
                Value::I64(x) => s.push_str(&format!("  {name}: i64 {x}\n")),
                Value::F32(x) => s.push_str(&format!("  {name}: f32 {x}\n")),
                Value::Bytes(b) => s.push_str(&format!("  {name}: {} raw bytes\n", b.len())),
            }
        }
        s
    }

    /// A fingerprint of this snapshot's exact bits. Two snapshots with the same digest are the
    /// same state, which is how a branch proves its origin was the one it meant.
    pub fn digest(&self) -> Digest {
        Digest(fnv64(&self.to_bytes()))
    }

    // ---------- bytes ----------

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        // self.version, not the build's VERSION: a snapshot read from a v1 file and written back
        // out must still be a v1 file. Unreachable while 1 is the only version, and a trap the
        // day it is not — silently relabelling someone's file and changing its digest.
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // flags

        put_varint(&mut out, self.meta.len() as u64);
        for (k, v) in &self.meta {
            put_string(&mut out, k);
            put_string(&mut out, v);
        }

        put_varint(&mut out, self.entries.len() as u64);
        for (name, value) in &self.entries {
            put_string(&mut out, name);
            out.push(value.kind_byte());
            match value {
                Value::Tensor(data, shape) => {
                    put_varint(&mut out, shape.len() as u64);
                    for d in shape {
                        put_varint(&mut out, *d as u64);
                    }
                    for x in data {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                Value::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
                Value::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
                Value::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
                Value::Bytes(b) => {
                    put_varint(&mut out, b.len() as u64);
                    out.extend_from_slice(b);
                }
            }
        }

        let digest = fnv64(&out);
        out.extend_from_slice(&digest.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Snapshot, Error> {
        if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
            return Err(Error::NotASnapshot {
                found: bytes[..bytes.len().min(MAGIC.len())].to_vec(),
            });
        }
        // The digest covers everything before the last 8 bytes, and it is checked before any of
        // the rest is believed: a corrupt length prefix could otherwise send the reader anywhere
        // on the way to discovering the file is corrupt.
        if bytes.len() < MAGIC.len() + 8 + 8 {
            return Err(Error::Truncated {
                wanted: MAGIC.len() + 16,
                left: bytes.len(),
            });
        }
        let split = bytes.len() - 8;
        let stored = u64::from_le_bytes(bytes[split..].try_into().expect("8 bytes"));
        let computed = fnv64(&bytes[..split]);
        if stored != computed {
            return Err(Error::BadDigest { stored, computed });
        }

        let mut r = Reader {
            bytes: &bytes[..split],
            at: MAGIC.len(),
        };
        let version = r.u32()?;
        if version != VERSION {
            return Err(Error::UnknownVersion {
                found: version,
                understood: VERSION,
            });
        }
        let flags = r.u32()?;
        if flags != 0 {
            return Err(Error::UnknownFlags { found: flags });
        }

        let mut meta = BTreeMap::new();
        for _ in 0..r.varint()? {
            let k = r.string()?;
            let v = r.string()?;
            // A duplicate entry name is a named error, so a duplicate metadata key should be
            // too rather than being silently collapsed by insert().
            if meta.insert(k.clone(), v).is_some() {
                return Err(Error::DuplicateEntry {
                    name: format!("metadata key {k:?}"),
                });
            }
        }

        let mut entries: Vec<(String, Value)> = Vec::new();
        // A set, not a scan over `entries` per entry: the entry count comes out of the file, so a
        // crafted 1 MB file of a few hundred thousand one-byte names would otherwise be a cheap
        // way to make the reader do quadratic work.
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        for _ in 0..r.varint()? {
            let name = r.string()?;
            if !seen.insert(name.clone()) {
                return Err(Error::DuplicateEntry { name });
            }
            let kind = r.u8()?;
            let value = match kind {
                0 => {
                    let rank = r.varint()? as usize;
                    let mut shape = Vec::with_capacity(rank.min(64));
                    for _ in 0..rank {
                        shape.push(r.varint()? as usize);
                    }
                    // The dimensions come out of the file, so the product is checked rather than
                    // computed: `[u32::MAX, u32::MAX]` would otherwise panic on overflow in a
                    // debug build and wrap to 0 in release, accepting an empty tensor carrying a
                    // nonsense shape.
                    let n = shape
                        .iter()
                        .try_fold(1usize, |acc, d| acc.checked_mul(*d))
                        .ok_or_else(|| Error::ImpossibleShape {
                            name: name.clone(),
                            shape: shape.clone(),
                        })?;
                    // Do not trust the count enough to pre-allocate for it either: a corrupt (but
                    // correctly digested) file should not be able to ask for all the memory.
                    let mut data = Vec::new();
                    for _ in 0..n {
                        data.push(r.f32()?);
                    }
                    Value::Tensor(data, shape)
                }
                1 => Value::U64(r.u64()?),
                2 => Value::I64(r.u64()? as i64),
                3 => Value::F32(r.f32()?),
                4 => {
                    let n = r.varint()? as usize;
                    Value::Bytes(r.take(n)?.to_vec())
                }
                k => return Err(Error::UnknownKind { kind: k, name }),
            };
            entries.push((name, value));
        }

        Ok(Snapshot { version, meta, entries })
    }

    /// Write to disk, atomically: into a temporary file beside the target, then rename over it.
    ///
    /// `fs::write` truncates in place, so a crash partway through saving over an existing
    /// checkpoint loses both the new snapshot and the old one. The digest means whatever
    /// survives fails loudly rather than being misread, which is the contract — but for a long
    /// run that checkpoints over one path, "fails loudly" still means the run is gone. A rename
    /// is atomic on the same filesystem, so the old file is intact until the new one is complete.
    pub fn save(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let path = path.as_ref();
        let bytes = self.to_bytes();
        // The temporary name was the process id alone, which is not unique enough to be a
        // temporary name. Two threads of ONE process checkpointing the same path -- which is what
        // `branches` invites -- picked the same file, and then interleaved `write`s produced a
        // file that is neither snapshot, with a digest over neither. The rename made the result
        // atomic and wrong rather than torn and wrong.
        //
        // And `fs::write` creates-or-truncates and follows symlinks, so anything that could
        // predict the name -- trivial, given a pid -- could leave a symlink there first and have
        // the snapshot written through it, wherever it pointed.
        //
        // So: a per-process counter for uniqueness, and `create_new` so the open FAILS on a name
        // that already exists instead of writing through it. Retry, because a collision is now a
        // reason to pick another name rather than an error for the caller.
        use std::io::Write as _;
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);

        let pid = std::process::id();
        let mut last = None;
        for _ in 0..32 {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let mut tmp = path.as_os_str().to_os_string();
            // Beside the target, not in /tmp: rename is only atomic within one filesystem.
            tmp.push(format!(".{pid}.{n}.tmp"));
            let tmp = std::path::PathBuf::from(tmp);

            let mut f = match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
                Ok(f) => f,
                // Taken already, by another thread or a planted file. Try the next name rather
                // than writing through whatever is there.
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last = Some(e);
                    continue;
                }
                Err(e) => return Err(e),
            };
            // Clean up the temporary file on every failure after it exists, not just a failed
            // rename: an interrupted write used to leave one behind for ever.
            let wrote = f.write_all(&bytes).and_then(|()| f.sync_all());
            drop(f);
            if let Err(e) = wrote.and_then(|()| std::fs::rename(&tmp, path)) {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
            return Ok(());
        }
        Err(last.unwrap_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "no free temporary name beside the target",
            )
        }))
    }

    /// Read a snapshot from disk. An IO failure and a bad snapshot are different problems, so
    /// they come back as different errors.
    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Result<Snapshot, Error>> {
        Ok(Snapshot::from_bytes(&std::fs::read(path)?))
    }

    // ---------- branching ----------

    /// Restore this snapshot into `subject`, run `f`, and do it again — `n` continuations, each
    /// starting from exactly this state.
    ///
    /// Doing it by hand is one forgotten restore away from a branch that started from the *last*
    /// branch's ending instead of the origin, and the mistake is invisible: the numbers are
    /// plausible. So the restoring lives here, where it cannot be forgotten. `f` gets the branch
    /// number, so each continuation can do something different with it.
    ///
    /// The origin is restored before *every* branch, including the first, so it does not matter
    /// what state `subject` was in when you called this.
    pub fn branches<S: Snapshotable, T>(
        &self,
        subject: &mut S,
        n: usize,
        mut f: impl FnMut(usize, &mut S) -> T,
    ) -> Result<Vec<T>, Error> {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            subject.restore(self)?;
            out.push(f(i, subject));
        }
        Ok(out)
    }
}

/// Something whose whole runtime state can be written down and put back.
///
/// `prefix` keeps two of them from clashing in one snapshot, so a model and its optimizer can
/// share a file.
pub trait Snapshotable {
    /// Write this thing's state into `into`, under `prefix`.
    fn snapshot_into(&self, into: &mut Snapshot, prefix: &str);

    /// Put the state back. Must restore *everything*: anything left out is a run that carries
    /// on differently, and that is exactly the bug this module exists to make impossible.
    fn restore_from(&mut self, from: &Snapshot, prefix: &str) -> Result<(), Error>;

    /// The whole thing as its own snapshot, with no prefix.
    fn snapshot(&self) -> Snapshot {
        let mut s = Snapshot::new();
        self.snapshot_into(&mut s, "");
        s
    }

    /// Restore from a snapshot made by [`Snapshotable::snapshot`].
    fn restore(&mut self, from: &Snapshot) -> Result<(), Error> {
        self.restore_from(from, "")
    }
}

fn key(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// An optimizer's state only makes sense next to the weights it was accumulated for, but it must
/// not *store* them: the model is already saving them, and a second copy is a quarter of the file
/// plus a question nobody wants to answer — which copy wins on restore. So the optimizer writes a
/// digest of the parameters it was holding, and checks it on the way back in.
///
/// The check is deliberately "the same weights", not "weights of the same shape". Restoring an
/// optimizer onto weights it never saw gives an `m` and `v` that are averages of someone else's
/// gradients, there is no shape mismatch to catch it, and training carries on looking healthy.
/// Read an f32 setting and refuse one that cannot be a setting.
///
/// **Restore is a second constructor, and it has to uphold what the first one does.** That is
/// already the stated reason `dropout.p` is range-checked on the way in: `Dropout::new` asserts
/// `0..=1` and the restore path bypassed it, so a crafted snapshot could install a rate the
/// constructor would have refused. The digest does not help -- the module says so itself, FNV-1a
/// is trivial to forge -- and nothing downstream looks at these again.
///
/// `AdamW::new` and `Sgd::new` asserting nothing is why this checks the *arithmetic* rather than
/// a constructor's opinion. Every rule below is read off `AdamW::step` and `Sgd::step`:
///
///   - `lr`, `weight_decay` and `momentum` are plain multipliers, so sign and magnitude are the
///     caller's choice and only a non-finite value is impossible. It is not a harmless one: a NaN
///     lr turns every weight into NaN on the next step, with no error anywhere.
///   - `beta1` and `beta2` must be in `[0, 1)`. `step` divides by `1 - beta.powi(t)`, so `1.0`
///     divides by zero, and outside the range the bias correction is not a correction.
///   - `eps` must be finite and `> 0`. It is the denominator guard in
///     `(v / fix2).sqrt() + eps`; at zero the guard is gone and below zero it can cancel the
///     square root and *create* the division by zero it exists to prevent.
///
/// Not range-checked beyond that on purpose: refusing a finite-but-unwise `lr` would stop a
/// deliberately odd setting from round-tripping, and "a value I would not choose" is a different
/// claim from "a value this cannot be".
fn setting(
    from: &Snapshot,
    prefix: &str,
    name: &'static str,
    must: &'static str,
    ok: impl Fn(f32) -> bool,
) -> Result<f32, Error> {
    let v = from.f32(&key(prefix, name))?;
    if ok(v) {
        Ok(v)
    } else {
        Err(Error::ImpossibleSetting {
            name,
            found_bits: v.to_bits(),
            must,
        })
    }
}

/// A multiplier: any finite value, because its sign and size are the caller's business.
const FINITE: &str = "a finite number";
/// A decay rate, used as `1 - beta^t` in a divisor.
const UNIT_INTERVAL: &str = "finite and in [0, 1)";
/// The denominator guard, which has to actually guard.
const POSITIVE: &str = "finite and greater than zero";

fn put_params_digest(into: &mut Snapshot, prefix: &str, params: &[Var]) {
    into.put_u64(key(prefix, "params.count"), params.len() as u64);
    into.put_u64(key(prefix, "params.digest"), digest_of(params).0);
}

fn check_params_digest(from: &Snapshot, prefix: &str, params: &[Var]) -> Result<(), Error> {
    let count = from.u64(&key(prefix, "params.count"))? as usize;
    if count != params.len() {
        return Err(Error::WrongCount {
            what: "parameters",
            wanted: params.len(),
            found: count,
        });
    }
    let stored = from.u64(&key(prefix, "params.digest"))?;
    let mine = digest_of(params).0;
    if stored != mine {
        return Err(Error::ParamsMoved { stored, found: mine });
    }
    Ok(())
}

/// A fingerprint of some parameters' exact values, shapes included.
pub fn digest_of(params: &[Var]) -> Digest {
    params.iter().fold(Digest::of_bytes(b"burst params"), |d, p| {
        let shape: Vec<u8> = p.shape().iter().flat_map(|n| (*n as u64).to_le_bytes()).collect();
        d.chain(Digest::of_bytes(&shape))
            .chain(Digest::of_f32(&p.value().to_vec()))
    })
}

/// Write a list of parameters as `<prefix>.<i>`, with a count. Used by every model's
/// implementation, so "the parameters" is written down one way.
pub fn put_params(into: &mut Snapshot, prefix: &str, params: &[Var]) {
    into.put_u64(key(prefix, "count"), params.len() as u64);
    for (i, p) in params.iter().enumerate() {
        into.put_tensor(key(prefix, &i.to_string()), &p.value());
    }
}

/// Read parameters back, checking the count and every shape **before** writing any of them, so a
/// mismatched model fails with nothing half-restored.
pub fn get_params(from: &Snapshot, prefix: &str, params: &[Var]) -> Result<(), Error> {
    let count = from.u64(&key(prefix, "count"))? as usize;
    if count != params.len() {
        return Err(Error::WrongCount {
            what: "parameters",
            wanted: params.len(),
            found: count,
        });
    }
    let mut values = Vec::with_capacity(params.len());
    for (i, p) in params.iter().enumerate() {
        values.push(from.tensor(&key(prefix, &i.to_string()), &p.shape())?);
    }
    for (p, v) in params.iter().zip(values) {
        p.set_value(v);
    }
    Ok(())
}

// ---------- the things burst can snapshot ----------

impl Snapshotable for crate::gpt::Gpt {
    /// Parameters, the dropout stream, and the config.
    ///
    /// The config goes in so that restoring into the wrong-sized model is caught by name
    /// ("width 32 against 64") rather than by a shape mismatch three entries in, and so that a
    /// snapshot found on disk in a year says what model it is for.
    fn snapshot_into(&self, into: &mut Snapshot, prefix: &str) {
        for (name, v) in config_fields(&self.cfg) {
            into.put_u64(key(prefix, &format!("cfg.{name}")), v as u64);
        }
        put_params(into, &key(prefix, "param"), &self.parameters());
        // The dropout stream is state, not configuration: restore the weights without it and the
        // next masks are different ones, so training carries on along a different path.
        into.put_f32(key(prefix, "dropout.p"), self.drop.p);
        into.put_u64(key(prefix, "dropout.rng"), self.drop.rng_state());
        into.put_u64(key(prefix, "dropout.training"), self.drop.training() as u64);
    }

    fn restore_from(&mut self, from: &Snapshot, prefix: &str) -> Result<(), Error> {
        for (name, mine) in config_fields(&self.cfg) {
            let theirs = from.u64(&key(prefix, &format!("cfg.{name}")))? as usize;
            if theirs != mine {
                return Err(Error::WrongCount {
                    what: config_word(name),
                    wanted: mine,
                    found: theirs,
                });
            }
        }
        // Read the dropout entries BEFORE get_params writes anything. All three of them, and
        // before rather than after, each for a reason a review had to point out:
        //
        //  - all three, because an earlier version wrote `dropout.p` and never read it back, so a
        //    restore into a model with a different rate succeeded and carried on at the wrong one;
        //  - before, because reading them after get_params meant a missing or wrong-kind dropout
        //    entry returned an error with the parameters already overwritten. That is the
        //    "half-restored is worse than not restored, it still runs" failure this module's own
        //    doc calls impossible. AdamW and Sgd already did it in this order; Gpt was the odd
        //    one out.
        // Checked, not just read. Dropout::new asserts 0..=1 and this path bypassed it, so a
        // hand-edited or crafted snapshot could restore p = 1.5 or NaN and the model would train.
        // `t` and the shapes already got this treatment; `p` is the same shape of problem.
        let p = from.f32(&key(prefix, "dropout.p"))?;
        if !(0.0..=1.0).contains(&p) {
            return Err(Error::ImpossibleDropoutRate {
                found_bits: p.to_bits(),
            });
        }
        let rng_state = from.u64(&key(prefix, "dropout.rng"))?;
        let training = from.u64(&key(prefix, "dropout.training"))? != 0;

        get_params(from, &key(prefix, "param"), &self.parameters())?;
        self.drop.p = p;
        self.drop.set_rng_state(rng_state);
        self.drop.set_training(training);
        Ok(())
    }
}

fn config_fields(c: &crate::gpt::Config) -> [(&'static str, usize); 6] {
    [
        ("vocab", c.vocab),
        ("ctx", c.ctx),
        ("width", c.width),
        ("layers", c.layers),
        ("heads", c.heads),
        ("tied", c.tied as usize),
    ]
}

/// So a config mismatch reads as "snapshot has 32 width, the model has 64" rather than
/// "32 parameters".
fn config_word(name: &str) -> &'static str {
    match name {
        "vocab" => "tokens in the vocabulary",
        "ctx" => "positions of context",
        "width" => "width",
        "layers" => "layers",
        "heads" => "attention heads",
        _ => "tied heads (1 or 0)",
    }
}

impl Snapshotable for crate::rng::Rng {
    /// Where the stream has got to.
    ///
    /// The module doc lists "the data order" as one of the three things a parameters-only
    /// checkpoint misses, and said "a snapshot here is all of it" — while providing no way to
    /// save an [`Rng`](crate::rng::Rng). A review pointed out that anyone following the
    /// documented pattern with a real batch sampler would have got a resume that was quietly
    /// *not* bit-identical, which is the exact failure this module exists to prevent. So the
    /// claim now has an implementation behind it.
    fn snapshot_into(&self, into: &mut Snapshot, prefix: &str) {
        into.put_u64(key(prefix, "rng.state"), self.state());
    }

    fn restore_from(&mut self, from: &Snapshot, prefix: &str) -> Result<(), Error> {
        *self = crate::rng::Rng::from_state(from.u64(&key(prefix, "rng.state"))?);
        Ok(())
    }
}

impl Snapshotable for crate::optim::AdamW {
    /// `m`, `v`, the step count `t`, and the settings.
    ///
    /// `t` is the one that is easy to miss and loud when you do: AdamW divides by
    /// `1 - beta^t`, so a restored run that starts again at `t = 0` takes a bias-corrected first
    /// step — the size of the learning rate in the gradient's direction, however small the
    /// gradient. That is a visible kick in the loss curve at exactly the point you resumed, and
    /// it looks like a bug in the model.
    fn snapshot_into(&self, into: &mut Snapshot, prefix: &str) {
        put_params_digest(into, prefix, self.params());
        // A count each, rather than inferring v's and decay's from m's. They cannot diverge in a
        // burst-written file, but a hand-edited or foreign one with a short v should get a
        // WrongCount naming the problem instead of a MissingEntry for "opt.v.3".
        into.put_u64(key(prefix, "m.count"), self.m().len() as u64);
        into.put_u64(key(prefix, "v.count"), self.v().len() as u64);
        into.put_u64(key(prefix, "decay.count"), self.decay().len() as u64);
        for (i, t) in self.m().iter().enumerate() {
            into.put_tensor(key(prefix, &format!("m.{i}")), t);
        }
        for (i, t) in self.v().iter().enumerate() {
            into.put_tensor(key(prefix, &format!("v.{i}")), t);
        }
        into.put_i64(key(prefix, "t"), self.t() as i64);
        into.put_f32(key(prefix, "lr"), self.lr);
        into.put_f32(key(prefix, "beta1"), self.betas.0);
        into.put_f32(key(prefix, "beta2"), self.betas.1);
        into.put_f32(key(prefix, "eps"), self.eps);
        into.put_f32(key(prefix, "weight_decay"), self.weight_decay);
        let decay: Vec<f32> = self.decay().iter().map(|&b| b as u8 as f32).collect();
        let n = decay.len();
        into.put_tensor(key(prefix, "decay"), &Tensor::from_vec(decay, &[n]));
    }

    fn restore_from(&mut self, from: &Snapshot, prefix: &str) -> Result<(), Error> {
        check_params_digest(from, prefix, self.params())?;
        let count = from.u64(&key(prefix, "m.count"))? as usize;
        for (what, name) in [
            ("optimizer slots", "m.count"),
            ("optimizer v slots", "v.count"),
            ("weight decay flags", "decay.count"),
        ] {
            let theirs = from.u64(&key(prefix, name))? as usize;
            if theirs != self.m().len() {
                return Err(Error::WrongCount {
                    what,
                    wanted: self.m().len(),
                    found: theirs,
                });
            }
        }
        // Read everything before writing anything: an optimizer half-restored still runs.
        let shapes: Vec<Vec<usize>> = self.m().iter().map(|t| t.shape().to_vec()).collect();
        let mut m = Vec::with_capacity(count);
        let mut v = Vec::with_capacity(count);
        for (i, shape) in shapes.iter().enumerate() {
            m.push(from.tensor(&key(prefix, &format!("m.{i}")), shape)?);
            v.push(from.tensor(&key(prefix, &format!("v.{i}")), shape)?);
        }
        // Not `as i32`: that silently truncates, so a corrupt-but-correctly-digested t of 2^32
        // would restore as 0, and a negative t makes AdamW's 1 - beta^t negative and flips the
        // sign of every step. The contract is "the right answer or say it cannot".
        let stored_t = from.i64(&key(prefix, "t"))?;
        let t = i32::try_from(stored_t)
            .ok()
            .filter(|t| *t >= 0)
            .ok_or(Error::ImpossibleStepCount { found: stored_t })?;
        let unit = |v: f32| v.is_finite() && (0.0..1.0).contains(&v);
        let lr = setting(from, prefix, "lr", FINITE, f32::is_finite)?;
        let b1 = setting(from, prefix, "beta1", UNIT_INTERVAL, unit)?;
        let b2 = setting(from, prefix, "beta2", UNIT_INTERVAL, unit)?;
        let eps = setting(from, prefix, "eps", POSITIVE, |v| v.is_finite() && v > 0.0)?;
        let wd = setting(from, prefix, "weight_decay", FINITE, f32::is_finite)?;
        let decay = from.tensor(&key(prefix, "decay"), &[count])?;

        self.set_state(m, v, t);
        self.lr = lr;
        self.betas = (b1, b2);
        self.eps = eps;
        self.weight_decay = wd;
        self.set_decay(decay.to_vec().iter().map(|&x| x != 0.0).collect());
        Ok(())
    }
}

impl Snapshotable for crate::optim::Sgd {
    /// The momentum buffers, plus the settings. A buffer is `None` until the first step that
    /// gave its parameter a gradient, and that distinction survives: `None` is not the same as
    /// zeros, because the first step uses `v = g` rather than `v = momentum * 0 + g`.
    fn snapshot_into(&self, into: &mut Snapshot, prefix: &str) {
        put_params_digest(into, prefix, self.params());
        let vel = self.velocity();
        into.put_u64(key(prefix, "velocity.count"), vel.len() as u64);
        for (i, slot) in vel.iter().enumerate() {
            match slot {
                Some(t) => {
                    into.put_u64(key(prefix, &format!("velocity.{i}.set")), 1);
                    into.put_tensor(key(prefix, &format!("velocity.{i}")), t);
                }
                None => {
                    into.put_u64(key(prefix, &format!("velocity.{i}.set")), 0);
                }
            }
        }
        into.put_f32(key(prefix, "lr"), self.lr);
        into.put_f32(key(prefix, "momentum"), self.momentum);
    }

    fn restore_from(&mut self, from: &Snapshot, prefix: &str) -> Result<(), Error> {
        check_params_digest(from, prefix, self.params())?;
        let count = from.u64(&key(prefix, "velocity.count"))? as usize;
        let params = self.params().len();
        if count != params {
            return Err(Error::WrongCount {
                what: "momentum slots",
                wanted: params,
                found: count,
            });
        }
        let shapes: Vec<Vec<usize>> = self.params().iter().map(|p| p.shape()).collect();
        let mut vel = Vec::with_capacity(count);
        for (i, shape) in shapes.iter().enumerate() {
            if from.u64(&key(prefix, &format!("velocity.{i}.set")))? == 0 {
                vel.push(None);
            } else {
                vel.push(Some(from.tensor(&key(prefix, &format!("velocity.{i}")), shape)?));
            }
        }
        let lr = setting(from, prefix, "lr", FINITE, f32::is_finite)?;
        let momentum = setting(from, prefix, "momentum", FINITE, f32::is_finite)?;
        self.set_velocity(vel);
        self.lr = lr;
        self.momentum = momentum;
        Ok(())
    }
}

// ---------- reading bytes ----------

fn put_string(out: &mut Vec<u8>, s: &str) {
    put_varint(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let left = self.bytes.len().saturating_sub(self.at);
        if left < n {
            return Err(Error::Truncated { wanted: n, left });
        }
        let out = &self.bytes[self.at..self.at + n];
        self.at += n;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }

    fn f32(&mut self) -> Result<f32, Error> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    /// A varint, refusing any encoding but the shortest one.
    ///
    /// Two spellings of the same number would mean a file could be re-serialised into different
    /// bytes than it arrived as, which quietly weakens the "same state, same bytes" property the
    /// digest rests on. So `0x80 0x00` (a long spelling of 0) is an error, and so is a final byte
    /// carrying bits that do not fit.
    fn varint(&mut self) -> Result<u64, Error> {
        let at = self.at;
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let b = self.u8()?;
            if shift == 63 && b > 1 {
                // Only one bit left to fill; anything more would be silently dropped.
                return Err(Error::BadVarint { at });
            }
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                // The shortest encoding never ends in a 0 byte unless the whole number is 0.
                if b == 0 && shift > 0 {
                    return Err(Error::BadVarint { at });
                }
                return Ok(v);
            }
            shift += 7;
            if shift >= 64 {
                return Err(Error::BadVarint { at });
            }
        }
    }

    fn string(&mut self) -> Result<String, Error> {
        let at = self.at;
        let n = self.varint()? as usize;
        let bytes = self.take(n)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| Error::BadUtf8 { at })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn sample() -> Snapshot {
        let mut rng = Rng::new(5);
        let mut s = Snapshot::new();
        s.meta("wrote", "a test").meta("step", "10");
        s.put_tensor("w", &Tensor::rand(&[3, 4], -1.0, 1.0, &mut rng));
        s.put_u64("rng", 0xdead_beef_cafe_f00d);
        s.put_i64("t", -17);
        s.put_f32("lr", 0.001);
        s.put("blob", Value::Bytes(vec![1, 2, 3, 250]));
        s
    }

    #[test]
    fn bytes_round_trip_exactly() {
        let s = sample();
        let back = Snapshot::from_bytes(&s.to_bytes()).expect("reads back");
        assert_eq!(s, back);
        assert_eq!(s.digest(), back.digest());
    }

    #[test]
    fn the_same_state_gives_the_same_bytes() {
        // Needed for a digest to mean anything, and it is why entries keep their order and the
        // metadata is a BTreeMap rather than a HashMap.
        assert_eq!(sample().to_bytes(), sample().to_bytes());
    }

    #[test]
    fn it_describes_itself_without_being_told_what_it_is() {
        let text = sample().describe();
        assert!(text.contains("w: tensor [3, 4], 12 numbers"), "{text}");
        assert!(text.contains("wrote = a test"), "{text}");
        assert!(text.contains("format version 1"), "{text}");
    }

    #[test]
    fn something_else_entirely_is_not_a_snapshot() {
        let e = Snapshot::from_bytes(b"hello there, I am a PNG").unwrap_err();
        assert!(matches!(e, Error::NotASnapshot { .. }), "{e}");
        assert!(e.to_string().contains("not a burst snapshot"));
    }

    #[test]
    fn an_empty_file_is_not_a_snapshot() {
        assert!(matches!(
            Snapshot::from_bytes(b"").unwrap_err(),
            Error::NotASnapshot { .. }
        ));
    }

    #[test]
    fn a_future_version_is_refused_by_name() {
        let mut b = sample().to_bytes();
        b[8..12].copy_from_slice(&999u32.to_le_bytes());
        // Fix the digest, so the version check is what rejects it rather than corruption.
        let split = b.len() - 8;
        let d = fnv64(&b[..split]);
        b[split..].copy_from_slice(&d.to_le_bytes());
        let e = Snapshot::from_bytes(&b).unwrap_err();
        assert_eq!(
            e,
            Error::UnknownVersion {
                found: 999,
                understood: 1
            }
        );
        assert!(e.to_string().contains("Refusing to guess"), "{e}");
    }

    #[test]
    fn one_flipped_bit_anywhere_is_caught() {
        let good = sample().to_bytes();
        // Every byte of the body, not just a convenient one.
        for i in MAGIC.len()..good.len() - 8 {
            let mut b = good.clone();
            b[i] ^= 1;
            match Snapshot::from_bytes(&b) {
                Err(Error::BadDigest { .. }) => {}
                other => panic!("flipping byte {i} gave {other:?}, not BadDigest"),
            }
        }
    }

    #[test]
    fn a_truncated_file_is_refused() {
        let good = sample().to_bytes();
        for cut in [1, 8, 12, 20, good.len() - 1] {
            assert!(
                Snapshot::from_bytes(&good[..cut]).is_err(),
                "a {cut}-byte file was accepted"
            );
        }
    }

    #[test]
    fn asking_for_the_wrong_shape_says_so() {
        let s = sample();
        let e = s.tensor("w", &[4, 3]).unwrap_err();
        assert_eq!(
            e,
            Error::WrongShape {
                name: "w".into(),
                wanted: vec![4, 3],
                found: vec![3, 4]
            }
        );
        assert!(e.to_string().contains("a different model"), "{e}");
    }

    #[test]
    fn asking_for_the_wrong_kind_says_so() {
        let s = sample();
        assert!(matches!(s.u64("w"), Err(Error::WrongKind { .. })));
        assert!(matches!(s.tensor("rng", &[1]), Err(Error::WrongKind { .. })));
    }

    #[test]
    fn asking_for_something_that_is_not_there_says_so() {
        assert_eq!(
            sample().tensor("nope", &[1]).unwrap_err(),
            Error::MissingEntry { name: "nope".into() }
        );
    }

    #[test]
    #[should_panic(expected = "already has an entry")]
    fn two_entries_with_one_name_is_a_bug_in_the_writer() {
        let mut s = Snapshot::new();
        s.put_u64("a", 1);
        s.put_u64("a", 2);
    }

    #[test]
    fn nan_and_the_two_zeros_survive_exactly() {
        let mut s = Snapshot::new();
        s.put_tensor(
            "odd",
            &Tensor::from_vec(vec![f32::NAN, 0.0, -0.0, f32::INFINITY, -f32::INFINITY], &[5]),
        );
        let back = Snapshot::from_bytes(&s.to_bytes()).expect("reads back");
        let v = back.tensor("odd", &[5]).expect("the tensor").to_vec();
        assert!(v[0].is_nan());
        assert_eq!(v[1].to_bits(), 0.0f32.to_bits());
        assert_eq!(v[2].to_bits(), (-0.0f32).to_bits(), "-0.0 must not come back as 0.0");
        assert_eq!(v[3], f32::INFINITY);
        assert_eq!(v[4], f32::NEG_INFINITY);
    }

    #[test]
    fn an_empty_snapshot_is_still_a_valid_one() {
        let back = Snapshot::from_bytes(&Snapshot::new().to_bytes()).expect("reads back");
        assert!(back.is_empty());
    }

    #[test]
    fn big_varints_round_trip() {
        let mut s = Snapshot::new();
        // A dimension that needs a multi-byte varint, and a name longer than 127 bytes.
        let name = "x".repeat(300);
        s.put_tensor(&name, &Tensor::zeros(&[200, 1]));
        let back = Snapshot::from_bytes(&s.to_bytes()).expect("reads back");
        assert_eq!(back.tensor(&name, &[200, 1]).expect("the tensor").numel(), 200);
    }

    #[test]
    fn a_digest_of_parameters_notices_a_single_changed_number() {
        let p = Var::param(Tensor::from_vec(vec![1.0, 2.0], &[2]));
        let before = digest_of(std::slice::from_ref(&p));
        p.set_value(Tensor::from_vec(vec![1.0, 2.000001], &[2]));
        assert_ne!(before, digest_of(std::slice::from_ref(&p)));
    }

    #[test]
    fn a_digest_of_parameters_notices_a_changed_shape() {
        // Same numbers, different shape, must not digest the same: an optimizer restored onto a
        // reshaped parameter is as wrong as one restored onto different values.
        let flat = Var::param(Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[4]));
        let square = Var::param(Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]));
        assert_ne!(
            digest_of(std::slice::from_ref(&flat)),
            digest_of(std::slice::from_ref(&square))
        );
    }

    // ---------- the deferred set ----------

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("burst-snap-{}-{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("temp dir");
        d
    }

    #[test]
    fn two_threads_saving_the_same_path_do_not_share_a_temporary_file() {
        // The defect: the temporary name was the pid alone, so every thread of one process chose
        // the SAME name. `branches` invites exactly this shape. Interleaved writes produced a file
        // that was neither snapshot, and the rename made it atomically wrong.
        //
        // The property is "whatever ends up at the path is one complete snapshot", so that is what
        // is asserted -- not the shape of the temporary name, which is an implementation detail
        // that could change without the bug coming back.
        let dir = tmp_dir("threads");
        let path = dir.join("ckpt.bbsnap");
        let mut a = Snapshot::new();
        a.put_u64("which", 1);
        a.put_tensor("big", &Tensor::zeros(&[64, 64]));
        let mut b = Snapshot::new();
        b.put_u64("which", 2);
        b.put_tensor("big", &Tensor::ones(&[64, 64]));

        for _ in 0..8 {
            std::thread::scope(|sc| {
                for s in [&a, &b] {
                    sc.spawn(|| s.save(&path).expect("save"));
                }
            });
            // Must be one of the two, whole and digest-clean -- never a blend of both.
            let got = Snapshot::load(&path).expect("io").expect("a complete snapshot");
            let which = got.u64("which").expect("which");
            assert!(which == 1 || which == 2, "got {which}");
            let shape = if which == 1 { 0.0 } else { 1.0 };
            let t = got.tensor("big", &[64, 64]).expect("the tensor of whichever won");
            assert!(
                t.to_vec().iter().all(|&x| x == shape),
                "the file mixes two snapshots: which={which} but the tensor disagrees"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_does_not_write_through_a_file_planted_at_the_temporary_name() {
        // `fs::write` creates-or-truncates and follows symlinks, and the old name was predictable
        // from the pid alone. A symlink planted there had the snapshot written wherever it
        // pointed. `create_new` makes the open fail instead, and save moves to the next name.
        let dir = tmp_dir("plant");
        let path = dir.join("ckpt.bbsnap");
        let elsewhere = dir.join("elsewhere");
        std::fs::write(&elsewhere, b"untouched").expect("write");

        // Plant at every name save could try first, for this pid, at the counter's current value.
        #[cfg(unix)]
        for n in 0..4u64 {
            let mut planted = path.as_os_str().to_os_string();
            planted.push(format!(".{}.{}.tmp", std::process::id(), n));
            let planted = std::path::PathBuf::from(planted);
            let _ = std::os::unix::fs::symlink(&elsewhere, &planted);
        }

        let mut snap = Snapshot::new();
        snap.put_u64("v", 7);
        snap.save(&path).expect("save should find a free name");

        assert_eq!(
            std::fs::read(&elsewhere).expect("read"),
            b"untouched",
            "the snapshot was written through a planted symlink"
        );
        let got = Snapshot::load(&path).expect("io").expect("snapshot");
        assert_eq!(got.u64("v").expect("v"), 7);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failed_save_leaves_no_temporary_file_behind() {
        let dir = tmp_dir("leftover");
        let path = dir.join("sub").join("ckpt.bbsnap"); // parent does not exist
        let mut snap = Snapshot::new();
        snap.put_u64("v", 1);
        assert!(snap.save(&path).is_err(), "saving into a missing directory should fail");
        let left: Vec<_> = std::fs::read_dir(&dir)
            .expect("read_dir")
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(left.is_empty(), "left behind: {left:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every optimizer setting, and what each one may be. Derived from the arithmetic in
    /// `AdamW::step` / `Sgd::step`, not from taste -- see `setting`.
    #[test]
    fn an_optimizer_setting_that_cannot_be_one_is_refused() {
        use crate::optim::{AdamW, Sgd};

        let params = || vec![Var::param(Tensor::zeros(&[2, 2]))];

        // The bad value is put into the optimizer and snapshotted from there, rather than poked
        // into the snapshot afterwards: that is the path a real file takes, and `put` refuses a
        // duplicate key anyway.
        let adam_bad: &[(&str, &[f32])] = &[
            ("lr", &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
            // 1.0 makes `1 - beta^t` zero, which `step` divides by.
            ("beta1", &[f32::NAN, 1.0, 1.5, -0.1, f32::INFINITY]),
            ("beta2", &[f32::NAN, 1.0, 1.5, -0.1, f32::INFINITY]),
            // eps is the denominator guard; at zero there is none.
            ("eps", &[f32::NAN, 0.0, -1e-8, f32::INFINITY]),
            ("weight_decay", &[f32::NAN, f32::INFINITY]),
        ];
        for (name, bad) in adam_bad {
            for &v in *bad {
                let mut opt = AdamW::new(params(), 1e-3);
                match *name {
                    "lr" => opt.lr = v,
                    "beta1" => opt.betas.0 = v,
                    "beta2" => opt.betas.1 = v,
                    "eps" => opt.eps = v,
                    "weight_decay" => opt.weight_decay = v,
                    other => panic!("unhandled setting {other}"),
                }
                let snap = opt.snapshot();
                let mut into = AdamW::new(params(), 1e-3);
                let err = into.restore(&snap).expect_err(&format!("{name} = {v} must be refused"));
                assert!(
                    matches!(err, Error::ImpossibleSetting { name: n, .. } if n == *name),
                    "{name} = {v} gave {err:?}"
                );
                // And the subject is untouched, which is the per-impl contract.
                assert_eq!(into.lr, 1e-3, "{name} = {v} partially restored the optimizer");
            }
        }

        // Sgd's two are plain multipliers: only non-finite is impossible.
        for name in ["lr", "momentum"] {
            for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut opt = Sgd::new(params(), 0.1, 0.9);
                match name {
                    "lr" => opt.lr = v,
                    _ => opt.momentum = v,
                }
                let snap = opt.snapshot();
                let mut into = Sgd::new(params(), 0.1, 0.9);
                let err = into.restore(&snap).expect_err("must be refused");
                assert!(
                    matches!(err, Error::ImpossibleSetting { name: n, .. } if n == name),
                    "{name} = {v} gave {err:?}"
                );
                assert_eq!((into.lr, into.momentum), (0.1, 0.9), "{name} partially restored");
            }
        }
    }

    #[test]
    fn a_setting_that_is_merely_unusual_still_round_trips() {
        // The control, and the reason the checks stop where they do. "A value I would not choose"
        // is a different claim from "a value this cannot be": a negative or enormous lr is a
        // deliberate choice and must survive a save/load, or validation has broken the format.
        use crate::optim::{AdamW, Sgd};
        let params = || vec![Var::param(Tensor::zeros(&[2, 2]))];

        let mut opt = AdamW::new(params(), 1e-3);
        opt.lr = -5.0;
        opt.weight_decay = -1.0;
        opt.betas = (0.0, 0.999_999);
        opt.eps = 1e-30;
        let snap = opt.snapshot();
        let mut back = AdamW::new(params(), 1e-3);
        back.restore(&snap).expect("an odd but possible AdamW must round-trip");
        assert_eq!(back.lr, -5.0);
        assert_eq!(back.weight_decay, -1.0);
        assert_eq!(back.betas, (0.0, 0.999_999));
        assert_eq!(back.eps, 1e-30);

        let sgd = Sgd::new(params(), -2.0, 1.5);
        let snap = sgd.snapshot();
        let mut back = Sgd::new(params(), 0.1, 0.9);
        back.restore(&snap)
            .expect("momentum above 1 diverges, but it is a choice, not an impossibility");
        assert_eq!((back.lr, back.momentum), (-2.0, 1.5));
    }
}
