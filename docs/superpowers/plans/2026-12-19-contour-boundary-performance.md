# Contour worker profiling

Use the frozen 1c89b2f7 package in `.test_runtime/contour-rust/verified` for the baseline.
Preserve frame order, image decoding, thresholds, geometry rules, GEOS and OpenCV operations, and file output.

1. Profile both worker configurations on 1793–1840, including dispatch, callbacks and collection. Run the uninstrumented matched layer, structural and Qt baselines separately.
2. Characterize worker ownership, offset handling, binary masks and GEOS inputs. Optimize only measured conversion, copying and redundant computation. Compare against the reference after each change.
3. Repeat the profile and uninstrumented benchmarks with the shipping extension. Run the regression, native, Inspector, Live MCP, distributed, offline, packaging and release checks. Record timings and limitations.

## Checkpoint

The frozen versions in `.test_runtime/contour-rust` are `verified` (before)
and `speed` (after). Use the matched reports with prefixes `overheadBase`
and `speed`. Worker traces and probes use `overhead-{build}-{mode}-{type}`.
The [performance report](../../quality/contour-boundary-performance-2026-12-19.md)
documents the resulting changes and verification.
