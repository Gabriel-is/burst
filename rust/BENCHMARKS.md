# burst benchmarks

**What this file is:** one machine, on one day, at one commit. Not what `burst` is.
Every row carries the **spread** beside the time — how much the machine moved while
measuring the same thing twice. **A difference smaller than the spread is not a
result.** Compare these against the *same command* on another machine or a later
commit; do not quote them on their own.

| | |
|---|---|
| measured | 2026-12-29 (UTC) |
| machine | Apple M6, 12 cores |
| os | macOS 27.2.1 aarch64 |
| gpu | Metal |
| rustc | rustc 1.100.1 (20ddd0171 2026-11-25) |
| cargo | cargo 1.100.1 (3acc79c0c 2026-11-05) |
| commit | `70a7fa2f9a9a-dirty` |
| profile | release |

Reproduce:

```
cargo run --release --example benchmarks -- --write
```

Best of 15 runs each, after an adaptive warm-up — runs are discarded until two consecutive timings agree within 10%, because the GPU path pays for shader compilation across its first two runs and a fixed single warm-up leaves that inside the timed set.

### Matrix multiply

`c = a · b`, both n x n, f32. GFLOP/s is 2n³ over the best time, ± the spread across the reps.

| n | lesson 1 triple loop | CPU kernel (lesson 7) | Metal (lesson 18) |
|---|---|---|---|
| 256² | 3.7 GF/s ±1% | 164.2 GF/s ±49% | 95.8 GF/s ±64% |
| 512² | 3.5 GF/s ±0% | 234.1 GF/s ±203% | 185.0 GF/s ±4% |
| 1024² | - | 286.4 GF/s ±96% | 637.0 GF/s ±5% |
| 2048² | - | 291.3 GF/s ±14% | 744.9 GF/s ±4% |

### One training step

Forward, backward and an AdamW step, on 8 x 64 tokens, vocab 96, 4 heads, tied head.
Milliseconds, best of the reps, with the spread.

| model | parameters | CPU | CPU spread | GPU matmuls | GPU spread |
|---|---|---|---|---|---|
| 64 wide, 2 layers | 110336 | 8.79 | 4.5% | 12.83 | 28.5% |
| 128 wide, 2 layers | 417280 | 17.24 | 2.8% | 19.93 | 16.3% |
| 256 wide, 4 layers | 3200512 | 89.37 | 2.0% | 97.66 | 3.7% |

### Snapshot and restore

Writing a model's whole state to bytes and reading it back, in memory (no disk).
MB/s is the snapshot's size over the best time.

| model | snapshot | to bytes | MB/s | from bytes | MB/s | restore |
|---|---|---|---|---|---|---|
| 64 wide, 2 layers | 1.33 MB | 1.22 ms | 1085 | 1.62 ms | 818 | 0.01 ms |
| 256 wide, 4 layers | 38.41 MB | 37.03 ms | 1037 | 47.09 ms | 816 | 0.18 ms |

### Deterministic mode

Forward and backward of the 128-wide model, with and without `determinism::enter()`.

| mode | ms | spread |
|---|---|---|
| ordinary | 15.604 | 48.4% |
| deterministic | 15.715 | 11.1% |
| ordinary again (the control) | 15.771 | 2.4% |

Deterministic mode measured +0.7% against a noise band of 48.4%. That is inside the band, so no cost was measurable. burst's kernels already accumulate in a fixed order, so the mode adds no arithmetic.

## Reading these

**Best of N, not the mean.** The best run is the one least interfered with by other work
on the machine; a mean on a shared machine measures the machine's other jobs. The spread
beside it is what says whether a difference between two bests means anything at all — and
on this repo's own history, it usually says no. The determinism work reported a 2.6%
difference as meaningful on a machine whose run-to-run spread was 13.7%, which is why the
spread is in every row rather than in a note.

**What would make a number here wrong:** a busy machine (check the spread), a debug build
(the header says which), or comparing across commits without re-running. The header
carries the machine, the date, the toolchain and the commit precisely so that a reader a
year from now can tell whether any of that still applies.
