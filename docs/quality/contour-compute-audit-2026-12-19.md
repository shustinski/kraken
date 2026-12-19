# Contour computation audit and verification, 19 December 2026

The original Python reference is `0e490454`. The starting point for this
follow-up is `c1c5e901`. The [first migration report](contour-rust-2026-12-19.md)
records the previous runs. This report covers fresh runs on the same machine
and the same ordered inputs. No recognition accuracy scoring or tuning was
performed.

## Boundary audit

The inventory covered all 651 Python source files under
`plugins/contour/src/contour`. We reviewed arithmetic, loops, direct numeric
library calls and callbacks from Rust, then followed active callers and
compatibility helpers. The local AST inventories are `inventory-pre.json`
and `inventory-verified.json`. They include UI and logging code. A syntax
scan alone cannot certify functional equivalence.

| Area | Work moved into Rust in this audit | Python or existing library responsibility |
|---|---|---|
| Editing | Edge and vertex ranking, translations, insertions, brush geometry, pasted-region clipping and merging, spatial lookup, dirty-state equality and hole matching | Qt coordinates and paths, selection cycles, undo commands, mutable domain records |
| Topology | Layer and cell indexes, edge projection, terminal geometry, mask conversion, registered transformations, overlay lookup and resumable candidate iteration | Validating manifests and user options, selecting observations, displaying findings, GEOS through Shapely |
| CIF and CV | Family ordering, slit search, linked-ring splitting, pixel conventions, body formatting, hole analysis and repair iteration | File encoding, atomic publication, Qt winding-fill rasterization, profilers and cancellation events |
| Images and vectors | Gradient fields, thumbnails, masks, clipping, debug images, hybrid output, conductor and contact geometry, existing feedback and Auto Tune candidate generation | Codecs, settings, Qt drawing and image lifetime, optimized OpenCV and NumPy operations |
| Execution | Memory-based worker admission and repair batches, alongside existing chunk scheduling, cancellation checks and progress | Spawned worker lifecycle, I/O callbacks, Qt signals, profiling, Kraken transport and job publication |

Rust calls the installed Python bindings for several optimized libraries
and constructs Python result records. Arrays stay local to the worker.
This still requires CPython and the GIL for some operations. The scheduler
bounds outstanding work and uses a memory estimate per worker. A single
third-party operation can allocate additional memory. No future recognition,
defect-detection or netlist features were added.

## Matched test_big runs

The user selected `tests/test_storage/test_big/img/m1` in place of the
4,422-frame layer. All 4,900 2,000 × 2,000 JPEGs (0000 through 4899) were
processed in filename order. The full run uses Gaussian blur (5 × 5, σ 0.8),
Otsu and default conductor extraction. The structural metal runs use frames
1793 through 1840 with no preprocessing. Comparison covers the pipeline,
settings, ordered per-frame paths, errors, polygon counts and every CIF
SHA-256. All runs used the same
[bounded worker harness](../../plugins/contour/scripts/benchmark_layer.py).

| Profile | Workers | Build | Seconds | Frames/s | Peak RSS (MB) |
|---|---:|---|---:|---:|---:|
| Full layer | 6 | Original Python | 277.31 | 17.67 | 1,181.2 |
| Full layer | 6 | Pre-audit Rust | 195.34 | 25.08 | 997.0 |
| Full layer | 6 | Final Rust | 165.56 | 29.60 | 965.0 |
| Structural | 1 | Original Python | 84.80 | 0.57 | 706.1 |
| Structural | 1 | Pre-audit Rust | 56.90 | 0.84 | 602.7 |
| Structural | 1 | Final Rust | 52.12 | 0.92 | 600.6 |
| Structural | 4 | Original Python | 30.39 | 1.58 | 1,871.3 |
| Structural | 4 | Pre-audit Rust | 24.38 | 1.97 | 1,752.3 |
| Structural | 4 | Final Rust | 19.57 | 2.45 | 1,732.0 |

All 4,900 full-layer and both sets of 48 structural CIFs matched byte for
byte. No frame errors occurred. GUI output also matched on all 48 frames.
The final full run took 40.3% less time than Python and 15.2% less time than
pre-audit Rust. Sampled peak RSS fell by 18.3% and 3.2% respectively.
Structural throughput scaled by 2.66× from one to four workers on the final build.

Wall time covers pool startup through shutdown, excluding hashing. Peak RSS
sums resident bytes across the process tree every 100 ms, in decimal MB.
Shared pages can be counted more than once and brief peaks can be missed.
Windows 11, i9-14900HX, 32 logical processors, 33.94 GB RAM, CPython 3.14.2,
OpenCV 5.0.0, NumPy 2.4.4 and Shapely 2.1.2. Runs on this development machine
overlapped some build and test activity. Temperature, load and cache state
can affect the observed differences. Two intermediate Rust builds also
matched all 4,900 files in 157.65 and 166.54 seconds.

| Offscreen GUI | Seconds | Median gap (ms) | p95 (ms) | Worst gap (ms) | Gaps > 50 ms |
|---|---:|---:|---:|---:|---:|
| Original Python | 15.38 | 16.01 | 16.67 | 20.05 | 0 |
| Pre-audit Rust | 6.55 | 16.00 | 16.74 | 23.56 | 0 |
| Final Rust | 5.91 | 16.00 | 16.63 | 20.03 | 0 |

The offscreen application used its real BatchProcessor with four workers,
two frames per chunk and a precise 16 ms Qt timer on the same 48 images
with Gaussian/Otsu preprocessing. Timing spans batch start to the finished
signal. This measures event-loop service intervals. Physical display paint
latency was outside the test. A separate million-polygon synthetic CIF
stream decoded in 0.632 s with a 20.65 ms worst Python heartbeat gap using
a counting consumer, excluding editor scene creation.

## Regression and application verification

- 1,819 Contour tests and 78 subtests passed, including the six icon tests
  run separately to isolate Qt palette state. Two SEM performance cases
  skipped because `KEEL_3W4_BS_12749.jpg` and `KALIBR3_2W3_10557.jpg` are
  absent. Excluded the two accuracy suites `test_via_regression.py` and
  `test_metal_golden.py`. A stale-thumbnail fixture now waits for every
  image reader before removing its temporary inputs on Windows.
- Five Rust tests passed. Strict offline Clippy passed for all targets with
  `-D warnings` after resolving the previous 67 warnings. No new lint
  suppressions were added. Rustfmt and Ruff checks passed. MSVC still prints
  a linker message about creating its import library.
- Mypy checked the same 94 changed Python files with the plugin configuration
  and the prior versions supplied as shadow files. Diagnostics fell from
  197 to 188, with no new diagnostics by file, message and error code.
  Existing Qt mixin typing errors remain in 11 files.
- Exact comparisons covered 160 additional CIF exports with shuffled records,
  holes, boxes and orphans, 2,500 saved-state comparisons, 180 solver outputs,
  18 SEM cases, 18 Auto Tune statistics records, candidate ordering and legacy
  helper outputs. Regression coverage includes rounding, strided masks,
  display colors, progress, cancellation, and resuming a trace across
  nested edits and a large neighborhood.
- 75 Kraken checks passed across the primary and extended suites, including
  the two opt-in tests rerun explicitly. The isolated Inspector cluster ran
  the PostgreSQL vector-stitch test. The real Agent pipeline restarted and
  published exact versions in dependency order. Inspector launched a
  connected Hub and the separate Live MCP tests exercised real windows.
  The integration environment reports a Starlette test-client deprecation.
- Live MCP drove the frozen Contour application through conductor recognition
  for one frame and all three test frames, declined optional repair, drew a
  rectangle, saved the modified frame and reloaded its CIF. Only 0000 changed.
  All final hashes matched the source GUI session. A separate packaged job
  used two spawned workers and matched the Python reference for three JPEGs.
  The packaged executable also ran in the HTTP compute-pool test with
  selected worker identities and reverse completion order. All participants
  ran on one machine. Physical inter-host networking was not exercised.

## Artifacts

Local evidence is in `.test_runtime/contour-rust`. The reference, pre-audit
and final runs use the prefixes `repeatOriginal`, `repeatBefore` and
`verified`. Each has `-full/report.json`, `-heavy1/report.json`,
`-heavy4/report.json` and `-gui/timer.json`. The corresponding isolated
source trees are `reference`, `auditBase` and `verified`. See the
[reproduction instructions](../../plugins/contour/rust/README.md).
Logs include `verified-suite.log`, `verified-icons.log`, `verified-kraken.log`,
`verified-stitch.log`, `verified-integration.log`, `verified-dag.log`,
`verified-live.log`, `verified-job.log`, `verified-pool.log`,
`verified-offline-tests.log`, `audit-clippy.log` and `audit-cargo.log`.

The benchmark extension and all three frozen staging trees have SHA-256
`036b6e58fc2fdee2aa34d0c917ee74d7e01810aaccf7af9ccecd11c5fc39723d`.
The offline build used a separate vendored Rust toolchain, a fresh Cargo
home and offline uv. Its separately linked wheel imported all three native
extensions in an isolated install target and passed 239 native integration
tests. The existing Python dependencies, MSVC and Windows SDK were available
on this workstation.

The local `verified-delivery` directory contains the CPython 3.14 x64
wheel, the Contour 0.10.1 installer, the Kraken Desktop and Admin 0.2.0
installers, and `SHA256SUMS.txt`. The Kraken builds used
`packaging/build_windows.ps1 -SkipInstallers` and Inno Setup 7 with
isolated output directories. The frozen Contour executable was run from
its staging directory. System installation on a clean machine and
physical multi-machine testing remain unverified. No version was bumped
and no artifacts were published.
