//! Tracing (`src/trace.rs`): burst's writer gives the same bytes as blackbox's own.
//!
//! `fixtures/blackbox/` was written by blackbox's writer (the scrub repo, `crates/blackbox`)
//! from the event sequence replayed below: every event kind, interned strings used again,
//! a float32 and float64s, NaN and infinity, a blob, a snapshot skipped as unchanged, two
//! marks, four segment rotations and a wall-clock anchor. `times.txt` holds what the
//! recording can't repeat: the random session id, the start time, and each event's
//! microseconds. Replaying with those must give identical files.

use burst::trace::{Trace, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

const LONG: &str = "a string longer than sixty-four characters, so it is stored inline as text";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/blackbox")
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("burst-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// Every file under `dir` (relative path -> bytes), leaving out `skip`.
fn files(dir: &Path, skip: &dyn Fn(&str) -> bool) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(d) = todo.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                todo.push(p);
                continue;
            }
            let rel = p.strip_prefix(dir).unwrap().to_string_lossy().replace('\\', "/");
            if !skip(&rel) {
                out.insert(rel, std::fs::read(&p).unwrap());
            }
        }
    }
    out
}

struct Times {
    session: u32,
    unix_ms: u64,
    us: HashMap<u64, u64>,
    clock: HashMap<u64, u64>,
}

fn times() -> Times {
    let text = std::fs::read_to_string(fixtures().join("times.txt")).unwrap();
    let mut t = Times {
        session: 0,
        unix_ms: 0,
        us: HashMap::new(),
        clock: HashMap::new(),
    };
    for line in text.lines() {
        let w: Vec<u64> = line.split(' ').skip(1).map(|x| x.parse().unwrap()).collect();
        match line.split(' ').next().unwrap() {
            "session" => t.session = w[0] as u32,
            "unix_ms" => t.unix_ms = w[0],
            "us" => drop(t.us.insert(w[0], w[1])),
            "clock" => drop(t.clock.insert(w[0], w[1])),
            other => panic!("unknown line {other}"),
        }
    }
    t
}

#[test]
fn same_bytes_as_blackbox() {
    let tm = times();
    let dir = scratch("trace-golden");
    let mut t = Trace::replay(&dir, "burst-golden", "1.0.0", tm.session, tm.unix_ms).unwrap();
    t.segment_bytes = 700;
    t.cap_bytes = 1 << 30;
    // Set the clock to what blackbox's run saw for the next event.
    let tick = |t: &mut Trace| {
        let us = tm.us.get(&(t.seq() + 1)).copied().unwrap_or(0);
        t.at(us);
    };

    tick(&mut t);
    let run = t.span_start(
        "run",
        None,
        &[
            ("seed", 7.into()),
            ("commit", "abc123".into()),
            (
                "config",
                Value::Text(r#"{"p":97,"frac":0.5,"steps":40000,"wd":1.0,"world":"lawful"}"#.into()),
            ),
        ],
    );
    tick(&mut t);
    let ev = t.span_start("eval", Some(&run), &[("phase", "train".into())]);
    tick(&mut t);
    t.event(
        "train.eval",
        &[
            ("step", 0.into()),
            ("loss", 2.5f64.into()),
            ("bits", 1.2345678901f64.into()),
            ("lr", 0.001f64.into()),
            ("phase", "train".into()),
            ("span", Value::Str(run.clone())),
        ],
    );
    tick(&mut t);
    t.event(
        "train.eval",
        &[
            ("step", 100.into()),
            ("loss", (-0.75f64).into()),
            ("bits", f64::NAN.into()),
            ("lr", f64::INFINITY.into()),
            ("phase", "train".into()),
            ("span", Value::Str(run.clone())),
        ],
    );
    tick(&mut t);
    t.event(
        "misc",
        &[
            ("delta", (-3i64).into()),
            ("big", i64::MIN.into()),
            ("none", Value::Null),
            ("no", false.into()),
            ("yes", true.into()),
            ("long", LONG.into()),
        ],
    );
    tick(&mut t);
    let c1 = t.claim(Some(&run), "loss fell below 2", 1.9f64.into());
    tick(&mut t);
    let c2 = t.claim(None, "137 tests pass", 137.into());
    tick(&mut t);
    t.claim(None, "no value given", Value::Null);
    tick(&mut t);
    t.verdict(&c1, true, Some(&ev), "");
    tick(&mut t);
    t.verdict(&c2, false, None, "measured 136");
    tick(&mut t);
    t.span_end(&ev, &[("ok", true.into())]);
    tick(&mut t);
    let small = t.blob(b"short output");
    t.event("out", &small);
    let mut big = vec![b'x'];
    for _ in 0..2500 {
        big.extend_from_slice("é".as_bytes());
    }
    tick(&mut t);
    let large = t.blob(&big);
    t.event("out", &large);
    for s in [
        r#"{"phase":"train","step":100}"#,
        r#"{"phase":"train","step":100}"#,
        r#"{"phase":"train","step":200}"#,
    ] {
        tick(&mut t);
        t.snapshot(s);
    }
    tick(&mut t);
    t.mark("loss spike");
    for i in 0..12i64 {
        tick(&mut t);
        t.event("tick", &[("i", i.into()), ("long", LONG.into())]);
    }
    tick(&mut t);
    t.snapshot(r#"{"phase":"train","step":200}"#);
    tick(&mut t);
    t.mark("after rotation");
    tick(&mut t);
    t.event("tick", &[("i", 99.into())]);
    // blackbox's writer added its once-a-minute wall-clock anchor here.
    tick(&mut t);
    t.clock(tm.clock[&(t.seq() + 1)]);
    tick(&mut t);
    t.span_end(&run, &[("ok", true.into()), ("loss", 1.5f32.into())]);
    assert_eq!(run, burst::trace::format_code(tm.session, 1));
    drop(t);

    let want = files(&fixtures(), &|p| p == "times.txt" || p == ".gitattributes");
    let got = files(&dir, &|p| p.ends_with(".alive"));
    assert_eq!(got.keys().collect::<Vec<_>>(), want.keys().collect::<Vec<_>>());
    for (name, bytes) in &want {
        let mine = &got[name];
        let first = mine.iter().zip(bytes).position(|(a, b)| a != b);
        assert!(
            mine == bytes,
            "{name}: {} bytes vs blackbox's {}, first difference at {first:?}",
            mine.len(),
            bytes.len()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_live_trace_on_the_real_clock() {
    let dir = scratch("trace-live");
    let mut t = Trace::open(&dir, "burst-test", "0").unwrap();
    let alive = dir.join(format!("bb-{}.alive", burst::trace::session_str(t.session())));
    assert!(alive.exists(), "a heartbeat while the trace is open");
    let run = t.span_start("run", None, &[("seed", 0.into())]);
    let seq = t.metric("train.eval", &run, 0, &[("loss", 2.0), ("acc", 0.25)]);
    assert_eq!(seq, 2);
    t.span_end(&run, &[]);
    // Written straight through: the bytes are on disk before the trace is closed.
    let seg = dir.join(format!("bb-{}-0001.bbx", burst::trace::session_str(t.session())));
    let bytes = std::fs::read(&seg).unwrap();
    assert!(bytes.starts_with(b"BBX1") && bytes.windows(10).any(|w| w == b"train.eval"));
    drop(t);
    std::thread::sleep(std::time::Duration::from_millis(300));
    assert!(!alive.exists(), "the heartbeat is removed when the trace closes");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn trace_from_args_only_when_asked() {
    let mut args: Vec<String> = ["97", "0.5"].map(String::from).to_vec();
    if std::env::var("BURST_TRACE").is_err() {
        assert!(burst::trace::from_args(&mut args).is_none());
    }
    let dir = scratch("trace-args");
    let mut args: Vec<String> = vec![
        "97".into(),
        "--trace".into(),
        dir.to_string_lossy().into_owned(),
        "0.5".into(),
    ];
    assert!(burst::trace::from_args(&mut args).is_some());
    assert_eq!(args, ["97", "0.5"]);
    let _ = std::fs::remove_dir_all(&dir);
}
