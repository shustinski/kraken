# Contour follow-up audit

Starting checkpoint `c1c5e901`. Scope is every production Python module and cross-language callback. Keep PyQt painting, signal handling, user settings and Kraken integration in Python. Preserve reference semantics, order and CIF bytes. Exclude accuracy evaluations. No release bump.

1. Freeze the previous extension and inventory Python arithmetic, native library calls, loops, and Rust callbacks. Inspect callers before changing boundaries.
2. Characterize remaining geometry, image, classification, batch, CIF, index and visualization kernels. Migrate by domain and test through the existing application interfaces.
3. Repair Clippy findings using named return types, grouped parameters and idiomatic algorithms. Require a clean strict all-target Clippy run.
4. Rebuild Python signatures, wheel and desktop bundles. Repeat plugin, Kraken, Inspector, Live MCP, distributed and offline checks. Compare all test_big frames and the fixed 48-frame structural workload against the original. Record throughput, memory, scalability and event-loop timing.

Local evidence and frozen inputs live in `.test_runtime/contour-rust`. Use `reference` for the original Python package and `auditBase` for the pre-audit Rust package. Benchmark profiles are produced by `plugins/contour/scripts/benchmark_layer.py`. Preserve the unrelated changes in the root ignore file and `graphify-offline-pkgs/`.



## Verification checkpoint

The final local source snapshot is `verified`. Matched reports use `repeatOriginal` (Python), `repeatBefore` (pre-audit Rust) and `verified` (delivery). The `repeatAfter` and `repeatShip` folders contain intermediate builds. Use the [verification record](../../quality/contour-compute-audit-2026-12-19.md) to distinguish results for the packaged binary. The installers and wheel are under `.test_runtime/contour-rust/verified-delivery`. No release was published.
