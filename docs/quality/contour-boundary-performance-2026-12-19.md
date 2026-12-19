# Contour worker performance, 19 December 2026

## Result

The six-worker `test_big` layer finished in **87.42 s**, down from **146.00 s**
on the immediately preceding Rust build, commit `1c89b2f7`. Throughput
increased by 67.0%. All 4,900 ordered frame records and CIF digests matched
both the pre-optimization run and the original Python reference at `0e490454`.
The original Python files were retained from the [migration verification](contour-compute-audit-2026-12-19.md).
Both Rust builds were measured again. No recognition accuracy scoring or
tuning was performed.

| Input | Workers | Seconds before → after | Frames/s before → after | Peak RSS in MB before → after |
|---|---:|---:|---:|---:|
| Full layer, 4,900 frames | 6 | 146.00 → 87.42 | 33.56 → 56.05 | 961.2 → 923.4 |
| Structural, 48 frames | 1 | 56.73 → 40.93 | 0.85 → 1.17 | 615.7 → 613.4 |
| Structural, 48 frames | 4 | 20.32 → 14.60 | 2.36 → 3.29 | 1,763.8 → 1,753.2 |

Time fell 40.1% on the layer and 27.8% and 28.2% on the structural runs.
Structural throughput scaled by 2.79× before and 2.80× after from one to
four workers. The full layer used Gaussian 5 × 5, σ 0.8, Otsu and the default
conductor settings. The structural runs used the same 48 files numbered
1793 through 1840 with empty preprocessing and structural metal enabled.
Each run preserved file order, settings, polygon counts and CIF bytes.
No frame errors occurred.

The [layer benchmark](../../plugins/contour/scripts/benchmark_layer.py) uses
the real batch worker, two frames per chunk and a bounded submission queue.
Wall time includes process startup and shutdown and excludes hashing.
Sampled RSS sums the process tree every 100 ms, including shared pages, and
can miss short peaks. Measurements were taken on the same Windows 11
Core i9-14900HX workstation with CPython 3.14.2, OpenCV 5.0.0, Shapely 2.1.2
and NumPy 2.4.4. The table uses one run per build and configuration.
Some compilation and verification overlapped, particularly during profiling.
File caching, machine load and temperature can affect these timings.

## Python and Rust interaction

The [worker profiler](../../plugins/contour/scripts/profile_worker.py) runs
the full processing and save path in one process. It produces cProfile data
or, separately, wraps selected entry points that can be opaque to cProfile
when PyO3 calls Python bindings. Probe counts are for these specific functions.
Inclusive time contains library computation and nested calls, so it cannot
be summed or interpreted as the cost of crossing the language boundary alone.
The uninstrumented table above is the end-to-end comparison.

| Selected calls, default 48 frames | Before | After |
|---|---:|---:|
| PolygonData.clone | 104,404 | 0 |
| Python calls to native integer_points | 52,202 | 0 |
| NumPy ascontiguousarray | 259,938 | 5,829 |
| NumPy asarray | 150,994 | 26,271 |
| Shapely polygons and is_valid, each | 47,990 | 26,271 |
| OpenCV calcHist | 96 | 0 |
| OpenCV convexHull | 52,202 | 0 |
| OpenCV contourArea | 297,968 | 126,405 |
| OpenCV findContours | 126,501 | 126,501 |
| OpenCV approxPolyDP | 114,404 | 114,404 |
| Native vector_extract and cif_body, each | 48 | 48 |

The default sample still produced 52,202 polygons. cProfile recorded
6,394,276 calls before and 2,349,980 after. The separate probes recorded
2.616 s and 0.008 s inside NumPy asarray, and 2.786 s and 0.633 s inside
Shapely polygons. These measurements overlap. The corresponding benefits
came from removing scalar boxing and avoidable repeated work.

- Rust reads contiguous OpenCV int32 points directly and fills typed NumPy
  arrays for GEOS and OpenCV. Other input layouts retain the conversion
  path. A repair operation remembers only the last rejected candidate and
  skips a duplicate validity check for identical vertices.
- The extractor reads fixed filters once per frame, uses the existing hull
  and parent-area checks when requested, and avoids extra mask copies.
  Normalized 0/255 masks skip histogram calculation and still return fresh
  storage. Grayscale inputs keep the original threshold rules.
- Component IDs index byte tables in Rust with checked bounds. OpenCV
  continues to determine connected components, contours and watershed.
- Export-only batch and headless workers omit the editor's recognition
  baseline. Nonzero offsets still apply. Timed and interactive callers
  retain independent editable and unmodified records by default.

The structural sample produced 5,457 polygons in both builds. Its 954
binary-mask calls fell from 5.71 to 0.71 cumulative profiled seconds,
and the 108 extraction calls from 13.83 to 6.86 s. Component-area filtering
fell from 2.36 to 1.56 s and seeded-component filtering from 2.19 to 1.42 s.
Gradient mask generation remained the largest measured cost at 22.22 s of
43.31 profiled seconds. The separate structural probe measured
472 OpenCV Gaussian blurs and 47 watershed calls on both builds. They took
7.35 and 4.69 s respectively after optimization, across all stages of the
worker. Structural processing still cloned 124,356 intermediate polygons
for tasks including cache isolation. The removed clones were the final
editor copies that the workers did not consume.

The default path still spends time tracing contours and checking distinct
outlines with GEOS. The native library algorithms and recognition settings
are unchanged.

## GUI and integration

Three offscreen Qt batch runs per build used the assembled application,
four workers, the same 48 default images and a precise 16 ms timer. The
run order was before/after, after/before, before/after. Median batch time
fell from 5.98 to 3.68 s. The median of the p95 timer intervals was 16.65
and 16.63 ms. Maximum gaps by run were 27.22, 34.88 and 28.69 ms before,
and 32.44, 30.35 and 23.48 ms after. All six runs reported completion and
matched every reference CIF. No gap exceeded 50 ms. This measures Qt event
processing, excluding physical screen latency.

- 1,832 Contour tests and 78 subtests passed, including 13 new regression
  cases. The six icon tests ran separately to isolate Qt palette state.
  Two performance cases skipped for absent SEM fixtures
  `KEEL_3W4_BS_12749.jpg` and `KALIBR3_2W3_10557.jpg`. The two accuracy
  suites were excluded as requested.
- 75 Kraken tests passed, including the real Agent pipeline restart,
  isolated PostgreSQL vector stitching, Inspector and Live MCP. The server
  test skipped in the initial suite and passed against a disposable cluster.
  A pre-existing Starlette test-client deprecation was reported.
- Packaged Contour processed one frame and a three-frame batch through Live
  MCP, performed an interactive rectangle edit, saved and reloaded CIF.
  Only the edited file changed. The separate two-process packaged job
  matched the original three output hashes. The packaged HTTP worker
  completed the distributed lease test in reverse completion order on a
  single host. Physical inter-host execution was outside this check.
- 960 synthetic extraction and mask comparisons, 160 shuffled CIF exports,
  180 solver checks, SEM cases, legacy helper outputs and Auto Tune
  statistics and candidate ordering matched. The million-polygon CIF
  streaming check counted every record in 0.631 s with a worst heartbeat
  gap of 17.11 ms.
- Five Rust tests, rustfmt, strict all-target Clippy, Ruff, mypy on all
  six changed production and profiling Python files, the release check
  and the graph update passed. The pre-existing Qt mixin typing errors
  described in the migration report are outside these six files.

## Packages and evidence

The benchmark and the frozen Contour, Kraken Desktop and Kraken Server
trees use the same native backend SHA-256
`f678072289c877e7db700a07982c84b699e88e1f241b614a313c4146d06114a4`.
The separately linked offline wheel used the vendor tree and a fresh
Cargo home. It passed 252 tests after installation without an index.
The wheel source files matched all 651 application Python files. PyInstaller
and Inno Setup 7 built the three installers. The frozen Contour staging
executable was exercised. Fresh-machine provisioning and running the
system installers remain unverified. No release was published.

Local evidence is under `.test_runtime/contour-rust`. Use
`speed-benchmark-summary.json`, `speed-gui-summary.json`,
`speed-native-hashes.json`, `speed-profiling-summary.json` and `speed-delivery/SHA256SUMS.txt`.
The full reports have prefixes `overheadBase` and `speed`. The profile and
probe directories use `overhead-{verified|speed}-{default|structural}-{profile|probe}`.
Here `verified` denotes the frozen pre-optimization build. Application, package
and test logs start with `speed-`. See the [profiling instructions](../../plugins/contour/rust/README.md).
