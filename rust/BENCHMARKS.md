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
| commit | `0ee6864d1dcf-dirty` |
| profile | release |

Reproduce:

```
cargo run --release --example benchmarks -- --write
```

Best of 15 runs each, after one warm-up.

### Matrix multiply

`c = a · b`, both n x n, f32. GFLOP/s is 2n³ over the best time.

| n | lesson 1 triple loop | CPU kernel (lesson 7) | Metal (lesson 18) | spread |
|---|---|---|---|---|
| 256² | 3.6 GF/s | 169.1 GF/s | 67.5 GF/s | 35.0% |
| 512² | 3.4 GF/s | 234.0 GF/s | 189.0 GF/s | 13.4% |
| 1024² | - | 281.0 GF/s | 354.3 GF/s | 16.4% |
| 2048² | - | 290.1 GF/s | 746.4 GF/s | 21.9% |

### One training step

Forward, backward and an AdamW step, on 8 x 64 tokens, vocab 96, 4 heads, tied head.
Milliseconds, best of the reps, with the spread.

| model | parameters | CPU | CPU spread | GPU matmuls | GPU spread |
|---|---|---|---|---|---|
| 64 wide, 2 layers | 110336 | 10.42 | 21.5% | 13.34 | 43.7% |
| 128 wide, 2 layers | 417280 | 18.06 | 2.0% | 22.41 | 2.5% |
| 256 wide, 4 layers | 3200512 | 90.73 | 1.5% | 67.15 | 58.1% |

### Snapshot and restore

Writing a model's whole state to bytes and reading it back, in memory (no disk).
MB/s is the snapshot's size over the best time.

| model | snapshot | to bytes | MB/s | from bytes | MB/s | restore |
|---|---|---|---|---|---|---|
| 64 wide, 2 layers | 1.33 MB | 1.22 ms | 1085 | 1.72 ms | 771 | 0.01 ms |
| 256 wide, 4 layers | 38.41 MB | 37.00 ms | 1038 | 47.17 ms | 814 | 0.19 ms |

### Deterministic mode

Forward and backward of the 128-wide model, with and without `determinism::enter()`.

| mode | ms | spread |
|---|---|---|
| ordinary | 16.432 | 15.8% |
| deterministic | 16.461 | 3.5% |
| ordinary again (the control) | 16.519 | 21.3% |

Deterministic mode measured +0.2% against a noise band of 21.3%. That is inside the band, so no cost was measurable. burst's kernels already accumulate in a fixed order, so the mode adds no arithmetic.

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
