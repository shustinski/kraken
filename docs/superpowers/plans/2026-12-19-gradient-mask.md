# Contour gradient-mask optimization

Start at `dfc162f3`. Preserve the source settings, stage order dependencies, OpenCV and GEOS algorithms, mask bytes and ordered CIF outputs. No recognition scoring.

1. Measure the actual gradient call in the 48-frame structural worker and save replay inputs and hashes. Rerun the full baseline with the frozen `speed` package.
2. Test and optimize measured redundant work in the Rust watershed path. Compare seeded masks, final masks, cancellation and boundary cases before accepting changes.
3. Repeat matched full-layer, structural, Qt, native, package, offline, Inspector, Live MCP and distributed checks. Record evidence in the quality report and keep the unrelated ignore-file changes intact.

The baseline and delivery snapshots are `speed` and `gradient` under
`.test_runtime/contour-rust`. The worker captures are `gradBefore` and
`gradAfter`. The layer runs are `maskBase` and `gradient`, with direct
comparisons of all masks in `grad-all-speed` and `grad-all-gradient`.
See the [verification record](../../quality/contour-gradient-2026-12-19.md).
