# Contour gradient recognition, 19 December 2026

## What changed

The gradient watershed supplies conductor recognition. The UI gradient
overlay and 3D display use separate code. This change preserves the
configured algorithms, parameters and file formats. Verification compared
results byte for byte and did not score or tune recognition accuracy.

The reference for this optimization was the frozen Rust build at
`dfc162f3` (`speed`). The optimized snapshot is `gradient`. The original
Python reference at `0e490454` supplied the ordered frame, setting, polygon
count and CIF contracts from the [earlier verification](contour-compute-audit-2026-12-19.md).

## All 4,900 gradient recognition masks

The [direct mask benchmark](../../plugins/contour/scripts/benchmark_gradient_layer.py)
processed every 2,000 × 2,000 JPEG from 0000 to 4899 in order with eight
processes, using the captured structural settings. All 4,900 grayscale input
and mask SHA-256 pairs agreed across three runs. The 48 common frames also
matched the real worker captures. The combined ordered contract SHA-256 was
`0d5cc02ac40d9214b1ff9779edaced43b49c2c27269a1132ee8ee8feca69cca2`.

| Build | Seconds | Frames/s | Peak process tree RSS in MB |
|---|---:|---:|---:|
| Prior build, repeat without packaging or test jobs | 379.37 | 12.92 | 1,244.8 |
| Optimized | 311.90 | 15.71 | 1,245.2 |

Elapsed time fell **17.8%** and throughput rose **21.6%** with essentially
unchanged peak memory. The first baseline (`grad-all-speed`, 459.90 s,
10.65 frames/s, 1,275.3 MB) overlapped package builds and other tests.
It was used for the digest comparisons. The table uses the faster repeated
baseline (`grad-quiet-speed`), run after `grad-all-gradient`. The end of
installer compression overlapped the start of the optimized run. This is
a workstation measurement, with one timing per build in the comparison.

This benchmark includes decoding, grayscale conversion, mask generation
and hashing. It omits polygon extraction and publishing. The end-to-end
structural comparison below covers 48 frames. The separate full default
batch covers all 4,900 CIFs.

## Batch measurements

| test_big workload | Processes | Seconds before → after | Frames/s before → after | Peak RSS MB before → after |
|---|---:|---:|---:|---:|
| Structural 1793–1840 | 1 | 42.95 → 33.01 | 1.12 → 1.45 | 586.5 → 572.0 |
| Structural 1793–1840 | 4 | 14.99 → 12.74 | 3.20 → 3.77 | 1,745.8 → 1,718.6 |
| Default 0000–4899 | 6 | 90.43 → 89.33 | 54.18 → 54.85 | 963.2 → 942.8 |

End-to-end structural time fell **23.2% with one process and 15.0% with
four**. Throughput scaled by 2.86× before and 2.59× after going from one
to four processes. A local process can now use an additional thread for
independent stages, so the process counts do not imply equal CPU use.
All three runs matched both references, with no frame errors or changes
to order, settings, counts or CIF bytes. The full default run used Gaussian
blur (5 × 5, σ 0.8) and Otsu. It is a regression check for the rest of the
pipeline. Its small timing difference cannot be attributed to gradient masks.

The [batch benchmark](../../plugins/contour/scripts/benchmark_layer.py)
used two-frame chunks and a bounded queue. Timings include process startup,
vectorization, publication and shutdown, excluding verification hashes.
The structural jobs used the existing S2 settings and no preprocessing.
Each table entry is a single fresh run on the same Windows 11 Core i9-14900HX
workstation with CPython 3.14.2, NumPy 2.4.4 and OpenCV 5.0.0. RSS sums the
process tree every 100 ms, may count shared pages repeatedly and can miss
short peaks. Load, caching and temperature affect timings.

## Gradient profile

The [gradient profiler](../../plugins/contour/scripts/profile_gradient.py)
captured the actual inputs of the structural worker. Across 48 frames, the
elapsed time inside `gradient_mask` fell from **19.756 to 14.013 s** (29.1%).
Median latency fell from 414.35 to 279.33 ms and p95 from 508.76 to
393.65 ms (exclusive quantiles). 47 calls were faster. Input, options,
mask and CIF digests agreed. Both builds made 47 watershed calls and
156 connected-component calls with statistics.

| Work inside gradient masks | Calls before → after | Reason |
|---|---:|---|
| Background blur, σ 12 | 62 → 48 | Reuse only the same smoothed frame at the same sigma |
| Morphology | 579 → 532 | Identical square axis openings run once |
| Bitwise OR | 420 → 373 | No union of the two identical outputs |
| Distance transform | 91 → 81 | Use component bounds to check if the border exception needs a radius |

Rust retains all three float32 Gaussian differences. Testing each against
the same limit and accumulating their union gives the same decision as
thresholding their maximum with zero. A byte mask replaces the full float
accumulator. The marker pass preserves groove precedence. Core and groove
seeds can run concurrently, followed by watershed alongside boundary
preparation. Voting still waits for both results. OpenCV watershed remained
the largest individual library call by cumulative duration (4.18 → 4.83 s).
The improvement comes from eliminating redundant work and overlapping
independent work. Nested operation times overlap and should not be added.

The helper has no queue. A per-process permit allows at most one additional
thread for 1–8 megapixel frames with single-threaded OpenCV, at least four
available logical CPUs and no `KRAKEN_COMPUTE_WORKERS`. When unavailable,
the caller runs serially. The caller joins every helper before returning, including on
errors. Four concurrent callers sharing a read-only test_big frame produced
24 matching masks, with at most one simultaneous helper in local mode and
none under a Kraken worker allocation.

The broader [worker probe](../../plugins/contour/scripts/profile_worker.py)
also produced identical CIFs for both profiles and both builds. It recorded
472 → 458 Gaussian blurs, 108 vector extractions and 48 CIF body calls in the
structural run. The optimized broad probe overlapped other verification
work. Use the dedicated matched profile and uninstrumented application
timings above for comparisons.

## Isolated replays and GUI

Three uninstrumented single-process replays per build ran the same 48
captured inputs in before/after, after/before, before/after order. The
timed region contained only `backend.gradient_mask`. Inputs were loaded
individually, then checked for mutation and compared with the stored mask
hashes outside timing. All 288 outputs matched. The three totals were
19.810, 19.773 and 19.822 s before and 13.429, 13.259 and 13.222 s after.
The median fell **33.1%**. The highest sampled process RSS across the
three runs fell from 187.4 to 165.5 MB (10 ms sampling).

An offscreen Qt application ran the same 48 frames with four workers and
a precise 16 ms timer. The structural batch took 12.45 → 10.47 s. Its p95
timer interval was 16.56 → 16.57 ms and its worst gap was 19.70 → 25.00 ms.
Across three default batches per build, the median wall time was
3.55 → 3.50 s and the median p95 was 16.59 → 16.62 ms. No gap exceeded
28.4 ms across all eight runs. All runs reported monotone progress to 48,
no errors and identical CIFs. These intervals measure Qt event processing
and exclude physical screen latency.

## Regression and application checks

- 1,843 Contour tests and 78 subtests passed. The 11 new cases cover
  background reuse and sigma changes, the three-scale accumulator,
  marker precedence, strides, dimensions, radius eligibility, owned output,
  serial parity and helper recovery after an exception. Six icon tests
  ran separately to isolate Qt palette state. The two SEM timing cases
  requiring `KEEL_3W4_BS_12749.jpg` and `KALIBR3_2W3_10557.jpg` skipped
  because the fixtures were absent. The two accuracy suites were excluded.
- 75 Kraken checks passed, including the Agent pipeline with restart, Live
  MCP and Inspector. The initially skipped remote vector stitching test
  passed in an isolated PostgreSQL cluster. Starlette emitted an existing
  test-client deprecation warning.
- The frozen Contour executable ran through Inspector and Live MCP offscreen.
  It processed one frame and a three-frame batch, declined polygon repair,
  switched off recognition for editing, drew a rectangle, saved and reloaded
  CIF. Both the batch hashes and the edited file set matched the reference.
  Separate packaged two-worker manifest jobs matched all three default
  and all 48 structural reference CIFs. The packaged HTTP worker passed
  the reverse-completion lease test on a single machine. Physical multi-host
  execution was not verified.
- 164 varied gradient cases matched the prior build, covering smoothing,
  core and groove seeds, levels and final masks. The 960 extraction cases,
  160 shuffled CIF exports, 180 solver cases, SEM processing checks, legacy
  helpers and ordered Auto Tune candidates matched their references. The
  million-polygon CIF stream finished in 0.792 s with a worst heartbeat
  gap of 16.60 ms.
- Five Rust tests, rustfmt, strict all-target Clippy, Ruff lint and format
  on changed Python files, mypy on both new scripts, the release check
  against main and the graph update passed.

## Packaging

PyInstaller and Inno Setup built all three installers. The benchmark,
Contour, Kraken Desktop and Kraken Server staging trees share backend SHA-256
`d5ded81ada8b6e53115d99562bdc0f1f2bbb463cd74eac8fc0f9b49e037f4625`.
The separately linked offline wheel used the vendored Rust sources with
a fresh Cargo home. Its archive passed integrity checks, all 651 Python
sources matched the checkout and all three native extensions matched the
offline installation. The installed wheel passed 263 tests. The packaged
Contour executable ran from staging. System installation on a clean machine
was not verified. No release was published or version changed.

Local evidence is in `.test_runtime/contour-rust`. The `gradient-delivery`
directory holds the wheel, installers and `SHA256SUMS.txt`. The `gradient-`
logs and JSON summaries cover tests, benchmarks, profiles, native hashes,
GUI and replays. Worker captures are in `gradBefore` and `gradAfter`.
Batch reports use `maskBase` and `gradient`. See the
[reproduction commands](../../plugins/contour/rust/README.md).
